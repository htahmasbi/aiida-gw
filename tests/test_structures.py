"""Tests for pure 2D structure transformation functions."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from aiida_gw.transformations.structures import (
    _center_slab,
    make_supercell,
    prepare_2d_structure,
    set_vacuum_z,
)


@pytest.fixture
def bn_structure():
    """A simple hexagonal BN monolayer in XY-plane with Z vacuum."""
    a = 2.5
    lattice = Lattice([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 15]])
    return Structure(lattice, ["B", "N"], [[0, 0, 0], [a / 2, a * np.sqrt(3) / 6, 0]])


class TestCenterSlab:
    def test_centers_along_axis(self, bn_structure):
        centered = _center_slab(bn_structure, axis=1)
        # slab should be near center of cell (~0.5) after centering
        assert abs(np.mean(centered.frac_coords[:, 1]) - 0.5) < 0.1

    def test_does_not_break_structure(self, bn_structure):
        centered = _center_slab(bn_structure, axis=1)
        assert centered.num_sites == bn_structure.num_sites
        assert centered.species == bn_structure.species


class TestSetVacuumZ:
    def test_vacuum_along_z(self, bn_structure):
        out = set_vacuum_z(bn_structure, vacuum=20)
        cell = out.lattice.matrix
        assert cell[2] == pytest.approx([0.0, 0.0, 20.0])

    def test_inplane_vectors_preserved(self, bn_structure):
        out = set_vacuum_z(bn_structure, vacuum=20)
        np.testing.assert_allclose(out.lattice.matrix[:2], bn_structure.lattice.matrix[:2], atol=1e-10)

    def test_slab_centered_along_z(self, bn_structure):
        out = set_vacuum_z(bn_structure, vacuum=20)
        assert np.mean(out.frac_coords[:, 2]) == pytest.approx(0.5, abs=1e-6)

    def test_interatomic_distances_preserved(self, bn_structure):
        out = set_vacuum_z(bn_structure, vacuum=20)
        assert out.get_distance(0, 1) == pytest.approx(bn_structure.get_distance(0, 1))

    def test_z_components_of_inplane_vectors_dropped(self, caplog):
        lattice = Lattice([[2.5, 0, 0.2], [0, 2.5, 0], [0, 0, 15]])
        s = Structure(lattice, ["B"], [[0, 0, 0]])
        out = set_vacuum_z(s, vacuum=20)
        assert out.lattice.matrix[0, 2] == 0.0
        assert "z components" in caplog.text


class TestPrepare2dStructure:
    def test_supercell_then_xy_layout(self, bn_structure):
        out = prepare_2d_structure(bn_structure, vacuum=18, supercell=[2, 2, 1])
        assert out.num_sites == 8
        assert out.lattice.matrix[2] == pytest.approx([0.0, 0.0, 18.0])


class TestMakeSupercell:
    def test_supercell_size(self, bn_structure):
        sc = make_supercell(bn_structure, [3, 3, 1])
        assert sc.num_sites == bn_structure.num_sites * 9

    def test_supercell_lattice(self, bn_structure):
        sc = make_supercell(bn_structure, [2, 1, 1])
        assert sc.lattice.matrix[0, 0] == pytest.approx(bn_structure.lattice.matrix[0, 0] * 2)

    def test_identity(self, bn_structure):
        sc = make_supercell(bn_structure, [1, 1, 1])
        assert sc.num_sites == bn_structure.num_sites
