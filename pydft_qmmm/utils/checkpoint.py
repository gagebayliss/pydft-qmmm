"""Save the latest simulation state."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pydft_qmmm.system import System


def write_checkpoint(system: System, directory: Path) -> None:
    """Overwrite the positions and velocities in the output directory."""
    np.save(directory / "positions.npy", system.positions)
    np.save(directory / "velocities.npy", system.velocities)


def load_checkpoint(system: System, directory: str | Path) -> None:
    """Restore positions and velocities for the same atoms in the same order."""
    directory = Path(directory)
    positions = np.load(directory / "positions.npy")
    velocities = np.load(directory / "velocities.npy")
    if (
        positions.shape != system.positions.shape
        or velocities.shape != system.velocities.shape
    ):
        raise ValueError("Checkpoint array shapes do not match the system")
    system.positions = positions
    system.velocities = velocities
