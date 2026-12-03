"""Functionality for building the OpenMM interface.

Attributes:
    NEEDS_CUTOFF: OpenMM nonbonded methods that require a cutoff.
    PERIODIC: OpenMM nonbonded methods that are periodic.
    SUPPORTED_FORCES: OpenMM force classes which can be processed by
        PyDFT-QMMM currently.
"""
from __future__ import annotations

__all__ = ["openmm_interface_factory"]

import math
import textwrap
from typing import TYPE_CHECKING

import numpy as np
import openmm
import openmm.app
import openmm.unit
from openmm.app import CharmmPsfFile
from openmm.app import CharmmParameterSet

from pydft_qmmm.utils import DependencyImportError
from pydft_qmmm.utils import compute_lattice_constants
from pydft_qmmm.utils import extract_virtual_sites
from pydft_qmmm.utils import PyDFTQMMMException

from . import openmm_interface

if TYPE_CHECKING:
    from pydft_qmmm import System

NEEDS_CUTOFF = ("PME", "EWALD", "CUTOFFPERIODIC", "CUTOFFNONPERIODIC")
PERIODIC = ("PME", "EWALD", "CUTOFFPERIODIC")
SUPPORTED_FORCES = (
    openmm.CMMotionRemover,
    openmm.CustomNonbondedForce,
    openmm.CustomBondForce,
    openmm.HarmonicAngleForce,
    openmm.HarmonicBondForce,
    openmm.NonbondedForce,
    openmm.PeriodicTorsionForce,
    openmm.RBTorsionForce,
    openmm.CustomTorsionForce,
    openmm.CMAPTorsionForce,
    openmm.DrudeForce,
)


def openmm_interface_factory(
        system: System,
        /,
        forcefield: list[str] | str,
        nonbonded_method: str = "PME",
        nonbonded_cutoff: float | int = 14.,
        pme_gridnumber: int | tuple[int, int, int] | None = None,
        pme_alpha: float | int | None = None,
        platform: str = "CPU",
        properties: dict[str,Any] | None = None,
        drude_anharmonic_prefactor: float = 0.0,
        drude_anharmonic_offset: float = 0.0,
        drude_anharmonic_power: float = 6.0,
) -> openmm_interface.OpenMMPotential:
    r"""Build the interface to OpenMM.

    Args:
        system: The system which will be tied to the OpenMM interface.
        forcefield: The files containing forcefield  and topology
            data for the system.
        nonbonded_method: The method for treating non-bonded
            interactions in OpenMM.
        nonbonded_cutoff: The distance
            (:math:`\mathrm{\mathring(A)^{-1}}`) at which to truncate
            close-range non-bonded interactions.
        pme_gridnumber: The number of grid points to include along each
            lattice edge in PME summation. 
        pme_alpha: The Gaussian width parameter in Ewald summation
            (:math:`\mathrm{nm^{-1}}`).
        platform: The platform to use for the OpenMM kernels. One of
            Reference, CPU, OpenCL, CUDA. 

        drude_anharmonic_prefactor: Coefficient in kJ/mol/angstrom**power.
            Zero disables the extra Drude-parent potential.
        drude_anharmonic_offset: Displacement in angstroms where the term starts.
        drude_anharmonic_power: Exponent of the excess displacement (greater than one).

    Returns:
        The OpenMM interface.
    """
    if isinstance(forcefield, str):
        forcefield = [forcefield]

    if pme_alpha is None:
        pme_alpha = 3.5 / openmm.unit.nanometer

    no_box = np.array_equal(system.box, np.zeros((3,3)))
    using_pme = nonbonded_method.upper() == "PME"
    if no_box and using_pme:
        raise ValueError("Cannot use PME without box vectors")

    if pme_gridnumber is None and not no_box:
        conservative_gridnumber = np.ceil(
            compute_lattice_constants(system.box)[0:3],
        ).astype(int) * 4
        # for efficient FFT
        pme_gridnumber = tuple([
            int(2**np.floor(np.log(num)/np.log(2)))
            for num in conservative_gridnumber
        ])
        # 64^3 for boxes [16, 32) A,
        # 128^3 for boxes [32, 64) A 
        # etc.

    elif isinstance(pme_gridnumber, int):
        pme_gridnumber = (pme_gridnumber,) * 3

    omm_box = [openmm.Vec3(*x)*openmm.unit.angstrom for x in system.box.T]
    if all(x := [fh.endswith(".xml") for fh in forcefield]):
        omm_topology = _build_omm_topology(system, forcefield)
        if np.any(system.box):
            omm_topology.setPeriodicBoxVectors(omm_box)
        omm_modeller = _build_omm_modeller(system, omm_topology)
        omm_forcefield = _build_omm_forcefield(forcefield)
        base_system = _build_omm_system(omm_forcefield, omm_modeller)
    elif not any(x):
        if len(x) > 1:
            # Assuming a set of CHARMM parameter files and a psf file.
            mask = [fh.endswith(".psf") for fh in forcefield]
            psf = forcefield.pop(mask.index(True))
            struct = CharmmPsfFile(psf)
            params = CharmmParameterSet(*forcefield)
            struct.box_vectors = omm_box
            base_system = struct.createSystem(params)
            omm_topology = struct.topology
        else:
            try:
                import parmed
            except ImportError:
                raise DependencyImportError(
                    "ParmEd",
                    "parsing AMBER, CHARMM, or GROMACS input files",
                    "https://github.com/ParmEd/ParmEd",
                )
            # Assuming the file is a GROMACS top and AMBER prmtop files
            struct = parmed.load_file(*forcefield)
            struct.box_vectors = omm_box
            base_system = struct.createSystem()
            omm_topology = struct.topology
        omm_modeller = _build_omm_modeller(system, omm_topology)
    else:
        raise OSError(
            (
                "Both FF XML and non-XML files have been provided as the "
                "forcefield data to the MM interface factory.  Mixing of "
                "forcefield file formats is not currently supported."
            ),
        )
    if nonbonded_method.upper() in PERIODIC:
        base_system.setDefaultPeriodicBoxVectors(*omm_box)
    _add_drude_anharmonic_force(
        base_system, drude_anharmonic_prefactor, drude_anharmonic_offset,
        drude_anharmonic_power,
    )
    _adjust_omm_forces(
        nonbonded_method,
        nonbonded_cutoff,
        pme_gridnumber,
        pme_alpha,
        base_system,
    )
    _adjust_system(system, base_system)
    system.build_virtual_sites(extract_virtual_sites(base_system))
    aux_system = _empty_omm_system(system)
    base_context = _build_omm_context(base_system, omm_modeller, platform, properties)
    aux_context = _build_omm_context(aux_system, omm_modeller, platform, properties)

    # Sanity check the PME settings.
    if nonbonded_method.upper() == "PME":
        if platform == "CPU":
            threads = base_context.getPlatform().getPropertyValue(
                base_context,
                "Threads",
            )
        else:
            threads = 1
        grid_size = (math.prod(pme_gridnumber) + 3) // 4
        grid_end = grid_size * (int(threads) + 1)
        if grid_end > 2**31:
            raise PyDFTQMMMException(
                textwrap.fill(
                    f"\nA PME grid size of {pme_gridnumber} with a "
                    f"thread count of {threads} causes an integer "
                    "overflow error in the CPU platform of OpenMM, "
                    "which uses single precision.  Please reduce "
                    "either the thread count or the fineness of the "
                    "PME grid.",
                ),
            )

    wrapper = openmm_interface.OpenMMPotential(
        system,
        base_context=base_context,
        aux_context=aux_context,
        base_force_mask=np.ones(system.positions.shape),
        aux_energy_group_force_mask=np.ones(system.positions.shape),
        aux_forces_group_force_mask=np.ones(system.positions.shape),
    )
    return wrapper


def _build_omm_topology(
        system: System,
        forcefield: list[str],
) -> openmm.app.Topology:
    """Build the OpenMM Topology object.

    Args:
        system: The system which will be tied to the OpenMM interface.
        forcefield: The files containing forcefield  and topology
            data for the system.

    Returns:
        The internal representation of system topology for OpenMM.
    """
    for fh in forcefield:
        openmm.app.Topology.loadBondDefinitions(fh)
    omm_topology = openmm.app.Topology()
    chains = {x: omm_topology.addChain(x) for x in np.unique(system.chains)}
    residue_map = system.residue_map
    for i in residue_map.keys():
        atoms = sorted(residue_map[i])
        residue = omm_topology.addResidue(
            system.residue_names[atoms[0]],
            chains[system.chains[atoms[0]]],
        )
        for j in atoms:
            element = None
            if system.elements[j].upper() not in {"EP", "LP"}:
                element = openmm.app.Element.getBySymbol(system.elements[j])
            _ = omm_topology.addAtom(
                system.names[j],
                element,
                residue,
            )
    omm_topology.createStandardBonds()
    return omm_topology


def _build_omm_modeller(
        system: System,
        omm_topology: openmm.app.Topology,
) -> openmm.app.Modeller:
    """Build the OpenMM Modeller object.

    Args:
        system: The system which will be tied to the OpenMM interface.
        omm_topology: The OpenMM representation of system topology.

    Returns:
        The internal representation of the system OpenMM, integrating
        the topology and atomic positions.
    """
    omm_pos = openmm.unit.Quantity(
        [openmm.Vec3(*x) for x in system.positions],
        openmm.unit.angstrom,
    )
    omm_modeller = openmm.app.Modeller(omm_topology, omm_pos)
    return omm_modeller


def _build_omm_forcefield(
        forcefield: list[str],
) -> openmm.app.ForceField:
    """Build the OpenMM ForceField object.

    Args:
        forcefield: The files containing forcefield  and topology
            data for the system.
        omm_modeller: The OpenMM representation of the system.

    Returns:
        The internal representation of the force field for OpenMM.
    """
    omm_forcefield = openmm.app.ForceField(*forcefield)
    return omm_forcefield


def _build_omm_system(
        omm_forcefield: openmm.app.ForceField,
        omm_modeller: openmm.app.Modeller,
) -> openmm.System:
    """Build the OpenMM System object.

    Args:
        omm_forcefield: The OpenMM representation of the forcefield.
        omm_modeller: The OpenMM representation of the system.

    Returns:
        The internal representation of forces, constraints, and
        particles for OpenMM.
    """
    omm_system = omm_forcefield.createSystem(
        omm_modeller.topology,
        rigidWater=False,
        residueTemplates={
            res: res.name for res
            in omm_modeller.topology.residues()
        },
    )
    omm_modeller.addExtraParticles(omm_forcefield)
    return omm_system


def _empty_omm_system(system: System, add_virtual_sites = True) -> openmm.System:
    """Build an empty OpenMM System object.

    Args:
        system: The system which will be tied to the OpenMM System.

    Returns:
        An internal representation of forces, constraints, and
        particles in OpenMM for a system with no forces or constraints.
    """
    omm_system = openmm.System()
    for i in range(len(system)):
        omm_system.addParticle(0.)
    if not (add_virtual_sites and len(system.virtual_site_indices)):
        return omm_system

    for i, site_index in enumerate(system.virtual_site_indices):
        site_type = system.virtual_types[i]
        if site_type == "drude":
            # DrudeForce in the base context supplies the spring. The auxiliary
            # context receives these independent particle coordinates directly.
            continue
        parents = tuple(int(p) for p in system.virtual_parents[i])
        parameters = system.virtual_parameters[i]
        if site_type == "two_average":
            site = openmm.TwoParticleAverageSite(*parents, *parameters)
        elif site_type == "three_average":
            site = openmm.ThreeParticleAverageSite(*parents, *parameters)
        elif site_type == "out_of_plane":
            w12, w13, wcross = parameters
            site = openmm.OutOfPlaneSite(*parents, w12, w13, wcross * 10.0)
        elif site_type == "local_coordinates":
            origin_weights, x_weights, y_weights, local_position = parameters
            site = openmm.LocalCoordinatesSite(
                parents, origin_weights, x_weights, y_weights,
                openmm.Vec3(*local_position) * openmm.unit.angstrom,
            )
        else:
            raise ValueError(f"Unsupported virtual-site type: {site_type}")
        omm_system.setVirtualSite(int(site_index), site)
    return omm_system


def _add_drude_anharmonic_force(
        system: openmm.System, prefactor: float, offset: float, power: float,
) -> None:
    """Add k * max(r - offset, 0)**power for each native Drude spring."""
    if not math.isfinite(prefactor) or prefactor < 0:
        raise ValueError("Drude anharmonic prefactor must be finite and nonnegative.")
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("Drude anharmonic offset must be finite and nonnegative.")
    if not math.isfinite(power) or power <= 1:
        raise ValueError("Drude anharmonic power must be finite and greater than one.")
    if prefactor == 0:
        return
    # OpenMM gives r in nm. Match the nonperiodic bonded displacement of the
    # native Drude spring and express the excess length in angstroms.
    bond = openmm.CustomBondForce(
        f"{float(prefactor)}*max(10*r-{float(offset)},0)^{float(power)}",
    )
    bond.setName("DrudeAnharmonicForce")
    for force in system.getForces():
        if isinstance(force, openmm.DrudeForce):
            for i in range(force.getNumParticles()):
                drude, parent, *_ = force.getParticleParameters(i)
                bond.addBond(drude, parent)
    if bond.getNumBonds():
        system.addForce(bond)


def _adjust_omm_forces(
        nonbonded_method: str,
        nonbonded_cutoff: int | float,
        pme_gridnumber: tuple[int, int, int] | None,
        pme_alpha: int | float | None,
        omm_system: openmm.System,
) -> None:
    r"""Adjust the OpenMM Nonbonded forces with appropriate settings.

    Args:
        nonbonded_method: The method for treating non-bonded
            interactions in OpenMM.
        nonbonded_cutoff: The distance
            (:math:`\mathrm{\mathring(A)^{-1}}`) at which to truncate
            close-range non-bonded interactions.
        pme_gridnumber: The number of grid points to include along each
            lattice edge in PME summation.
        pme_alpha: The Gaussian width parameter in Ewald summation
            (:math:`\mathrm{nm^{-1}}`).
        omm_system: The OpenMM representation of forces, constraints,
            and particles.
    """
    for i, force in enumerate(omm_system.getForces()):
        force.setForceGroup(i)
        if type(force) not in SUPPORTED_FORCES:
            raise ValueError(f"{type(force)}")
        if isinstance(force, openmm.NonbondedForce):
            if nonbonded_method.upper() in NEEDS_CUTOFF:
                force.setCutoffDistance(nonbonded_cutoff*openmm.unit.angstrom)
            if nonbonded_method.upper() == "PME":
                force.setNonbondedMethod(openmm.NonbondedForce.PME)
                if (pme_alpha is not None and pme_gridnumber is not None):
                    force.setPMEParameters(pme_alpha, *pme_gridnumber)
        if isinstance(force, openmm.CustomNonbondedForce):
            if nonbonded_method.upper() in NEEDS_CUTOFF:
                force.setCutoffDistance(nonbonded_cutoff*openmm.unit.angstrom)
            if nonbonded_method.upper() in PERIODIC:
                force.setNonbondedMethod(
                    openmm.CustomNonbondedForce.CutoffPeriodic,
                )


def _adjust_system(
        system: System,
        omm_system: openmm.System,
) -> None:
    """Replace system masses and charges with those from the forcefield.

    Args:
        system: The system whose masses and charges will be updated.
        omm_system: The OpenMM representation of forces, constraints,
            and particles.
    """
    masses = []
    charges = []
    for force in omm_system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            for atom in range(omm_system.getNumParticles()):
                masses.append(
                    omm_system.getParticleMass(atom) / openmm.unit.daltons,
                )
                q, _, _ = force.getParticleParameters(
                    atom,
                )
                charges.append(q / openmm.unit.elementary_charge)
    system.masses[:] = masses
    system.charges[:] = charges


def _build_omm_context(
        omm_system: openmm.System,
        omm_modeller: openmm.app.Modeller,
        platform: str = "CPU",
        properties: dict[str,Any] | None = None,
) -> openmm.Context:
    """Build the OpenMM Context object.

    Args:
        omm_system: The OpenMM representation of forces, constraints,
            and particles.
        omm_modeller: The OpenMM representation of the system.
        plaform: The platform to use for the OpenMM kernels.
            Reference, CPU, OpenCL, CUDA.

    Returns:
        The OpenMM machinery required to perform energy and force
        calculations, containing the System object and the specific
        platform to use, which is currently just the CPU platform.
    """
    omm_integrator = openmm.VerletIntegrator(1. * openmm.unit.femtosecond)
    omm_platform = openmm.Platform.getPlatformByName(platform)
    if platform.upper() == "CUDA" or platform.upper() == "OPENCL":
        if properties is None:
            properties = {
                "Precision" : "double", # necessary for converging Drudes w/ CUDA
            } # maybe shouldn't be a default... can be a big performance hit
        omm_context = openmm.Context(
            omm_system,
            omm_integrator,
            omm_platform,
            properties,
        )
    else:
        omm_context = openmm.Context(
            omm_system,
            omm_integrator,
            omm_platform,
        )
    omm_context.setPositions(omm_modeller.positions)
    omm_context.computeVirtualSites()
    return omm_context
