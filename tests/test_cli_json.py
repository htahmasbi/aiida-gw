"""Tests for loading MC2D JSON entries in the CLI (filters applied before submission)."""

import json

import pytest
from pymatgen.core import Lattice, Structure


@pytest.fixture
def json_file(tmp_path):
    s = Structure(Lattice.hexagonal(3.18, 20.0), ["Mo", "S", "S"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.58], [1 / 3, 2 / 3, 0.42]])
    entries = []
    for i, mag in enumerate(["non-magnetic", "ferromagnetic", "antiferromagnetic", None]):
        entries.append({"id": f"mc2d-{i}", "mc2d_id": f"mc2d-{i}", "formula": "MoS2", "elements": ["Mo", "S"],
                        "nelements": 2, "structure": s.as_dict(), "band_gap": 1.6, "magnetic_state": mag,
                        "dataset_version": "pbe-v1"})
    path = tmp_path / "mc2d_2elements_1.json"
    path.write_text(json.dumps(entries))
    return path


def _load(json_file, **kw):
    from aiida_gw.cli import _load_structures_from_json
    from aiida_gw.core.config import GwConfig, ProjectConfig

    cfg = ProjectConfig(gw=GwConfig(resolve_from_files=False))
    return _load_structures_from_json([json_file], None, None, None, 100, cfg, "none", **kw)


def test_exclude_magnetic(aiida_tmp_profile, json_file):
    nodes = _load(json_file, exclude_magnetic=True)
    assert sorted(n.base.extras.get("mc2d_id") for n in nodes) == ["mc2d-0", "mc2d-3"]


def test_magnetic_kept_by_default(aiida_tmp_profile, json_file):
    assert len(_load(json_file)) == 4
