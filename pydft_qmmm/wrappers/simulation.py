"""The class for organizing and running simulations.
"""
from __future__ import annotations

__all__ = ["Simulation"]

import logging
import time
import csv
from pathlib import Path
from typing import Literal
from typing import TYPE_CHECKING

import numpy as np

from pydft_qmmm.calculators import CalculatorPlugin
from pydft_qmmm.utils import ELEMENT_TO_MASS
from pydft_qmmm.utils import Loggable
from pydft_qmmm.utils.checkpoint import load_checkpoint
from pydft_qmmm.utils.checkpoint import write_checkpoint
from pydft_qmmm.integrators import IntegratorPlugin
from pydft_qmmm.plugins import CalculatorCenter
from pydft_qmmm.plugins import CalculatorWrap
from pydft_qmmm.plugins import IntegratorWrap 
from pydft_qmmm.plugins import Stationary
from pydft_qmmm.plugins import Plugin

if TYPE_CHECKING:
    from typing import Any
    from pydft_qmmm.calculators import Calculator
    from pydft_qmmm.hamiltonians import StandaloneHamiltonian
    from pydft_qmmm.integrators import Integrator
    from pydft_qmmm.system import System

logger = logging.getLogger(__name__)
logger.setLevel(20)


class Simulation(Loggable):
    """Organizes and performs simulations.

    Args:
        system: The system to simulate.
        integrator: The integrator describing how the system evolves.
        hamiltonian: The Hamiltonian describing how calculations are
            performed.
        calculator: A user-defined energy and force calculator, which
            may be provided in place of a Hamiltonian object.
        plugins: A list of plugins to apply to the calculator or
            integrator objects before simulation.
        output_directory: Directory for logs and checkpoints.
        checkpoint_interval: Overwrite positions.npy and velocities.npy
            on each text or CSV energy write by default ("log"), and on
            the final step of each run. With both logs off, only the final
            step is saved. Set a positive step interval to override the
            schedule or None to disable checkpoints.
        restart_from: Directory containing positions.npy and velocities.npy
            for the same atoms in the same order. Frame numbering starts at zero.
        strict: Raise FileNotFoundError if a restart file is missing.
            By default, warn and start from the supplied system.
        kwargs: Additional options to provide to the logging
            functionality, see :class:`pydft_qmmm.utils.logging.Loggable`
            for a list of options.

    Attributes:
        _frame: The current frame of the simulation, defaults to zero
            upon instantiation.
    """
    _frame: int = 0

    def __init__(
            self,
            system: System,
            integrator: Integrator,
            hamiltonian: StandaloneHamiltonian | None = None,
            calculator: Calculator | None = None,
            plugins: list[Plugin] | None = None,
            output_directory: str | Path = ".",
            checkpoint_interval: int | Literal["log"] | None = "log",
            restart_from: str | Path | None = None,
            strict: bool = False,
            **kwargs: Any,
    ) -> None:
        self._checkpoint_intervals: tuple[int, ...] | None
        if checkpoint_interval == "log":
            self._checkpoint_intervals = tuple(
                kwargs.get(f"{kind}_write_interval", 1)
                for kind in ("log", "csv") if kwargs.get(f"{kind}_write", True)
            )
        elif checkpoint_interval is None:
            self._checkpoint_intervals = None
        elif isinstance(checkpoint_interval, int) and checkpoint_interval > 0:
            self._checkpoint_intervals = (checkpoint_interval,)
        else:
            raise ValueError("checkpoint_interval must be positive, 'log', or None")
        if restart_from is not None:
            load_checkpoint(system, restart_from, strict=strict)
        self.output_directory = Path(output_directory)
        # Perform logging setup
        super().__init__(output_directory=str(output_directory), **kwargs)
        for handler in self.handlers:
            logger.addHandler(handler)

        # TODO: find more robust way to do this
        self._write_interval_1 = kwargs.get("log_write_interval",1)
        self._write_interval_2 = kwargs.get("csv_write_interval",1)

        # Set calculator and build if necessary.
        if calculator is not None:
            self.calculator = calculator
        elif hamiltonian is not None:
            self.calculator = hamiltonian.build_calculator(system)
        else:
            raise TypeError
        # Perform additional simulation setup.
        self._offset = np.zeros(system.positions.shape)
        if system.box.any():
            pass
            self.calculator.register_plugin(CalculatorWrap(), 0)
#             integrator.register_plugin(IntegratorWrap(), 0)
        if system.select("subsystem I"):
            pass
            self.calculator.register_plugin(CalculatorCenter(), 0)


        self.system = system
        self.integrator = integrator
        # Apply plugins.
        if plugins is not None:
            self._register_plugins(plugins)

    def run_dynamics(self, steps: int) -> None:
        """Perform a given number of simulation steps.

        Args:
            steps: The number of steps to take.
        """
        #### timing ####
#         with open('pydft_timing.csv',mode='a') as file:
# 
#             headers = ["step","step_time","integrate_time","write_time","log_time","calculate_time"]
#             writer = csv.writer(file)
#             writer.writerow(headers)
        ################

        self.calculate_energy_forces()
        for i in range(steps):
            #### timing ####
            start_time = time.perf_counter()
            ################

            new_positions, new_velocities = self.integrator.integrate(
                self.system,
            )
            #### timing ####
            integrate_time = time.perf_counter()
            ################
            self.system.positions = new_positions
            self.system.velocities = new_velocities
            #### timing ####
            write_time = time.perf_counter()
            ################

            unwrapped_positions = self.system.positions.base + self._offset

            logger.info(
                "",
                extra={
                    "frame": self._frame,
                    "positions": unwrapped_positions,
                    "box": self.system.box.base,
                },
            )

            #### timing ####
            log_time = time.perf_counter()
            ################

            self._frame += 1
            self.calculate_energy_forces()
            if self._checkpoint_intervals is not None and (
                i == steps - 1
                or any(self._frame % n == 0 for n in self._checkpoint_intervals)
            ):
                write_checkpoint(self.system, self.output_directory)

            #### timing ####
#             calculate_time = time.perf_counter()
# 
#             step_delta_t = calculate_time - start_time
#             integrate_delta_t = integrate_time - start_time
#             write_delta_t = write_time - integrate_time 
#             log_delta_t = log_time - write_time 
#             calculate_delta_t = calculate_time - log_time
#             data = [i,step_delta_t,integrate_delta_t,write_delta_t,log_delta_t,calculate_delta_t]
#             with open('pydft_timing.csv',mode='a') as file:
#                 writer = csv.writer(file)
#                 writer.writerow(data)
            ################



    def calculate_energy_forces(self) -> None:
        """Update total system energy and forces on atoms in the system.
        """
        #### time ####
        time_0 = time.perf_counter()
        ##############

        temp = self.system.positions.base.copy()
        results = self.calculator.calculate(True,False)

        #### time ####
        time_1 = time.perf_counter()
        ##############

        self.system.forces = results.forces

        condition_1 = self._frame % self._write_interval_1 == 0
        condition_2 = self._frame % self._write_interval_2 == 0
        if condition_1 or condition_2:
            # we don't need to calculate this every timestep, expensive w/ MM only
            kinetic_energy = self.integrator.compute_kinetic_energy(
                self.system,
            )

            energy = {
                "Total Energy": kinetic_energy + results.energy,
                ".": {
                    "Kinetic Energy": kinetic_energy,
                    "Potential Energy": results.energy,
                    ".": results.components,
                },
            }

            self.energy = energy

            self._offset += temp - self.system.positions.base
            logger.info("", extra={"frame": self._frame, "energy": self.energy})

        time_2 = time.perf_counter()
        
        time_3 = time.perf_counter()
#         print(f"Calculator call: {time_1 - time_0:.5f}s")
#         print(f"Kinetic energy: {time_2 - time_1:.5f}s")

    def _register_plugins(self, plugins: list[Plugin]) -> None:
        """Dynamically load plugins for calculators and integrators.

        Args:
            plugins: A list of plugins to apply to the calculator or
                integrator objects.
        """
        for plugin in plugins:
            if isinstance(plugin, CalculatorPlugin):
                self.calculator.register_plugin(plugin)
            elif isinstance(plugin, IntegratorPlugin):
                self.integrator.register_plugin(plugin)
            else:
                raise TypeError
