"""Save the latest simulation state."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

if TYPE_CHECKING:
    from pydft_qmmm.system import System


def write_checkpoint(system: System, directory: Path) -> None:
    """Overwrite the positions and velocities in the output directory."""
    np.save(directory / "positions.npy", system.positions)
    np.save(directory / "velocities.npy", system.velocities)


def load_checkpoint(
        system: System,
        directory: str | Path,
        strict: bool = False,
) -> None:
    """Restore positions and velocities for the same atoms in the same order.

    If either file is missing, warn and leave the system unchanged.
    Set strict=True to raise FileNotFoundError instead.
    """
    directory = Path(directory)
    try:
        positions = np.load(directory / "positions.npy")
        velocities = np.load(directory / "velocities.npy")
    except FileNotFoundError as error:
        if strict:
            raise
        warn(
            f"Checkpoint file {error.filename} is missing. "
            "Using the supplied system positions and velocities.",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    if (
        positions.shape != system.positions.shape
        or velocities.shape != system.velocities.shape
    ):
        raise ValueError("Checkpoint array shapes do not match the system")
    system.positions = positions
    system.velocities = velocities
