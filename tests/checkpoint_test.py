from __future__ import annotations

from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest

from pydft_qmmm import Atom
from pydft_qmmm import Simulation
from pydft_qmmm import System
from pydft_qmmm import VerletIntegrator
from pydft_qmmm.calculators import Results
from pydft_qmmm import load_checkpoint
from pydft_qmmm.utils.checkpoint import write_checkpoint


def make_simulation(directory, **kwargs):
    calculator = Mock()
    calculator.calculate.return_value = Results(forces=np.ones((1, 3)))
    return Simulation(
        system=System([Atom(mass=1.)]),
        integrator=VerletIntegrator(1),
        calculator=calculator,
        output_directory=directory,
        log_write=kwargs.pop("log_write", False),
        csv_write=kwargs.pop("csv_write", False),
        dcd_write=False,
        **kwargs,
    )


@pytest.mark.parametrize("interval, writes", [(1, 5), (2, 3), (None, 0)])
def test_checkpoint_interval(tmp_path, interval, writes):
    simulation = make_simulation(tmp_path, checkpoint_interval=interval)
    with patch(
        "pydft_qmmm.wrappers.simulation.write_checkpoint",
        wraps=write_checkpoint,
    ) as writer:
        simulation.run_dynamics(5)
    assert writer.call_count == writes
    if interval is None:
        assert not list(tmp_path.glob("*.npy"))
    else:
        for name in ("positions", "velocities"):
            np.testing.assert_array_equal(
                np.load(tmp_path / f"{name}.npy"),
                getattr(simulation.system, name),
            )


@pytest.mark.parametrize("present", [None, "positions.npy", "velocities.npy"])
def test_missing_checkpoint(tmp_path, present):
    if present:
        np.save(tmp_path / present, np.ones((1, 3)))
    with pytest.warns(RuntimeWarning, match="Checkpoint file .* is missing"):
        simulation = make_simulation(tmp_path / "next", restart_from=tmp_path)
    np.testing.assert_array_equal(simulation.system.positions, np.zeros((1, 3)))
    np.testing.assert_array_equal(simulation.system.velocities, np.zeros((1, 3)))
    simulation.run_dynamics(1)

    with pytest.raises(FileNotFoundError):
        make_simulation(tmp_path / "strict", restart_from=tmp_path, strict=True)


def test_checkpoint_shape_mismatch(tmp_path):
    system = System([Atom(mass=1.)])
    np.save(tmp_path / "positions.npy", np.ones((1, 3)))
    np.save(tmp_path / "velocities.npy", np.ones((2, 3)))
    with pytest.raises(ValueError, match="shape"):
        load_checkpoint(system, tmp_path)
    np.testing.assert_array_equal(system.positions, np.zeros((1, 3)))


def test_restart_matches_uninterrupted_run(tmp_path):
    original = make_simulation(tmp_path)
    original.run_dynamics(3)
    resumed = make_simulation(tmp_path / "next", restart_from=tmp_path)
    resumed.run_dynamics(2)
    reference = make_simulation(tmp_path / "reference", checkpoint_interval=None)
    reference.run_dynamics(5)
    np.testing.assert_array_equal(
        resumed.system.positions, reference.system.positions,
    )
    np.testing.assert_array_equal(
        resumed.system.velocities, reference.system.velocities,
    )


def test_invalid_checkpoint_interval(tmp_path):
    with pytest.raises(ValueError, match="checkpoint_interval"):
        make_simulation(tmp_path, checkpoint_interval=0)


def test_checkpoint_follows_energy_logs(tmp_path):
    with patch("pydft_qmmm.wrappers.simulation.logger") as logger:
        simulation = make_simulation(
            tmp_path, log_write=True, csv_write=True,
            log_write_interval=2, csv_write_interval=3,
        )
        with patch("pydft_qmmm.wrappers.simulation.write_checkpoint") as writer:
            frames = []
            writer.side_effect = lambda *_: frames.append(simulation._frame)
            simulation.run_dynamics(7)
        assert frames == [2, 3, 4, 6, 7]
        energy_frames = [
            call.kwargs["extra"]["frame"] for call in logger.info.call_args_list
            if "energy" in call.kwargs["extra"]
        ]
        assert energy_frames == [0, 2, 3, 4, 6]
        for handler in simulation.handlers:
            handler.close()
