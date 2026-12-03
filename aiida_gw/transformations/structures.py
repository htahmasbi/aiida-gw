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


def unwrap_layer(structure: Structure, axis: int = 2) -> Structure:
    """Return a copy whose layer is contiguous along *axis* (no atoms split across the cell boundary).

    The cell is cut at the largest gap between atomic planes along *axis* (the vacuum), so the
    layer occupies fractional coordinates ``[0, thickness/|c|]`` without changing any
    interatomic distance.
    """
    result = structure.copy()
    frac = np.mod(np.array(result.frac_coords), 1.0)
    f = frac[:, axis]
    order = np.sort(f)
    gaps = np.diff(np.concatenate([order, [order[0] + 1.0]]))
    start = order[(int(np.argmax(gaps)) + 1) % len(order)]  # first atom after the vacuum gap
    frac[:, axis] = np.mod(f - start + 1e-9, 1.0) - 1e-9
    return Structure(
        lattice=result.lattice,
        species=[site.species for site in result],
        coords=frac,
        coords_are_cartesian=False,
        site_properties=result.site_properties or None,
    )


def layer_thickness(structure: Structure) -> float:
    """Thickness (Å) of the 2D layer along Z, accounting for periodic wrapping along c."""
    z = unwrap_layer(structure, axis=2).cart_coords[:, 2]
    return float(z.max() - z.min())


def set_vacuum_z(structure: Structure, vacuum: float = 20.0, min_vacuum_gap: float = 0.0) -> Structure:
    """Return the 2D layer in the XY plane with a cell of length *vacuum* along Z.

    In-plane vectors ``a``/``b`` keep their x/y components; ``c`` becomes
    ``[0, 0, L]`` with ``L = max(vacuum, thickness + min_vacuum_gap)``, so thick
    layers still get at least *min_vacuum_gap* of empty space. The layer is first made contiguous in the original cell
    (atoms split across the boundary along c are moved to the right periodic image),
    then centered along Z. This is the orientation required by periodic RI-RS GW in
    CP2K (``PERIODIC XY``).
    """
    old_lattice = structure.lattice.matrix
    a_old, b_old = old_lattice[0], old_lattice[1]
    if abs(a_old[2]) > 1e-3 or abs(b_old[2]) > 1e-3:
        logger.warning(
            "In-plane lattice vectors have z components (a_z=%.4f, b_z=%.4f); they are dropped.",
            a_old[2], b_old[2],
        )

    unwrapped = unwrap_layer(structure, axis=2)
    cart = unwrapped.cart_coords
    thickness = float(cart[:, 2].max() - cart[:, 2].min())
    if thickness + min_vacuum_gap > vacuum:
        logger.info(
            "Layer thickness %.2f Å: cell length along Z raised from %.2f to %.2f Å (min_vacuum_gap %.2f Å).",
            thickness, vacuum, thickness + min_vacuum_gap, min_vacuum_gap,
        )
        vacuum = thickness + min_vacuum_gap
    if vacuum - thickness < 10.0:
        logger.warning(
            "Layer thickness %.2f Å leaves only %.2f Å of vacuum in a %.2f Å cell.",
            thickness, vacuum - thickness, vacuum,
        )

    new_lattice = Lattice([
        [a_old[0], a_old[1], 0.0],
        [b_old[0], b_old[1], 0.0],
        [0.0, 0.0, vacuum],
    ])
    cart = cart - [0.0, 0.0, cart[:, 2].min() + thickness / 2 - vacuum / 2]
    return Structure(
        lattice=new_lattice,
        species=[site.species for site in unwrapped],
        coords=cart,
        coords_are_cartesian=True,
    )


def make_supercell(structure: Structure, scaling: list[int]) -> Structure:
    """Return a supercell scaled by *scaling* (e.g. ``[3, 3, 1]``)."""
    s = structure.copy()
    s.make_supercell(scaling)
    return s


def prepare_2d_structure(
    structure: Structure,
    vacuum: float = 20.0,
    supercell: list[int] | None = None,
    min_vacuum_gap: float = 0.0,
) -> Structure:
    """Prepare a 2D structure for GW: supercell, layer in XY, cell length along Z of
    ``max(vacuum, thickness + min_vacuum_gap)``."""
    if supercell:
        structure = make_supercell(structure, supercell)
    return set_vacuum_z(structure, vacuum=vacuum, min_vacuum_gap=min_vacuum_gap)
