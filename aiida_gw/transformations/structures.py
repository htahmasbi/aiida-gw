from __future__ import annotations

import logging

import numpy as np
from pymatgen.core import Lattice, Structure

logger = logging.getLogger(__name__)


def _center_slab(structure: Structure, axis: int = 1) -> Structure:
    """Center slab in the cell along a given axis using circular statistics."""
    result = structure.copy()
    frac = np.array(result.frac_coords)[:, axis]
    mean_angle = np.arctan2(
        np.mean(np.sin(2 * np.pi * frac)),
        np.mean(np.cos(2 * np.pi * frac)),
    )
    mean = mean_angle / (2 * np.pi)
    shift = 0.5 - mean
    vec = [0, 0, 0]
    vec[axis] = shift
    result.translate_sites(list(range(len(result))), vec)
    return result


def set_vacuum_z(structure: Structure, vacuum: float = 20.0) -> Structure:
    """Return the 2D layer in the XY plane with a cell of length *vacuum* along Z.

    In-plane vectors ``a``/``b`` keep their x/y components; ``c`` becomes
    ``[0, 0, vacuum]``. Atoms are centered along Z. This is the orientation
    required by periodic RI-RS GW in CP2K (``PERIODIC XY``).
    """
    old_lattice = structure.lattice.matrix
    a_old, b_old = old_lattice[0], old_lattice[1]
    if abs(a_old[2]) > 1e-3 or abs(b_old[2]) > 1e-3:
        logger.warning(
            "In-plane lattice vectors have z components (a_z=%.4f, b_z=%.4f); they are dropped.",
            a_old[2], b_old[2],
        )

    new_lattice = Lattice([
        [a_old[0], a_old[1], 0.0],
        [b_old[0], b_old[1], 0.0],
        [0.0, 0.0, vacuum],
    ])
    result = Structure(
        lattice=new_lattice,
        species=[site.species for site in structure],
        coords=[site.coords for site in structure],
        coords_are_cartesian=True,
    )
    return _center_slab(result, axis=2)


def make_supercell(structure: Structure, scaling: list[int]) -> Structure:
    """Return a supercell scaled by *scaling* (e.g. ``[3, 3, 1]``)."""
    s = structure.copy()
    s.make_supercell(scaling)
    return s


def prepare_2d_structure(
    structure: Structure,
    vacuum: float = 20.0,
    supercell: list[int] | None = None,
) -> Structure:
    """Prepare a 2D structure for GW: supercell, layer in XY, cell length *vacuum* along Z."""
    if supercell:
        structure = make_supercell(structure, supercell)
    return set_vacuum_z(structure, vacuum=vacuum)
