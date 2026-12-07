"""Tests for config models."""

import pytest
from pydantic import ValidationError

from aiida_gw.core.config import (
    Cp2kConfig,
    ElementOverride,
    GwConfig,
    MetadataOptions,
    ProjectConfig,
    config_from_inputs,
)


class TestMetadataOptions:
    def test_to_dict(self):
        opts = MetadataOptions()
        d = opts.to_dict()
        assert d == {
            "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 8},
            "max_wallclock_seconds": 36000,
            "withmpi": True,
        }

    def test_to_dict_custom(self):
        opts = MetadataOptions(num_machines=4, num_mpiprocs_per_machine=16, max_wallclock_seconds=72000, withmpi=False)
        d = opts.to_dict()
        assert d == {
            "resources": {"num_machines": 4, "num_mpiprocs_per_machine": 16},
            "max_wallclock_seconds": 72000,
            "withmpi": False,
        }

    def test_to_dict_with_memory(self):
        opts = MetadataOptions(
            num_machines=2, num_mpiprocs_per_machine=64, memory_per_machine="38400M"
        )
        d = opts.to_dict()
        assert d["resources"]["num_machines"] == 2
        assert d["resources"]["num_mpiprocs_per_machine"] == 64
        assert "#SBATCH --mem=38400M" in d["custom_scheduler_commands"]

    def test_to_dict_memory_gb(self):
        opts = MetadataOptions(memory_per_machine="600G")
        d = opts.to_dict()
        assert d["custom_scheduler_commands"] == "#SBATCH --mem=600G\n"

    def test_to_dict_with_partition(self):
        opts = MetadataOptions(partition="cpu-genoa")
        d = opts.to_dict()
        assert d["custom_scheduler_commands"] == "#SBATCH --partition=cpu-genoa\n"

    def test_to_dict_memory_and_partition(self):
        opts = MetadataOptions(memory_per_machine="600G", partition="cpu-genoa")
        d = opts.to_dict()
        assert "#SBATCH --mem=600G" in d["custom_scheduler_commands"]
        assert "#SBATCH --partition=cpu-genoa" in d["custom_scheduler_commands"]

    def test_to_dict_no_scheduler_commands(self):
        opts = MetadataOptions()
        d = opts.to_dict()
        assert "custom_scheduler_commands" not in d


class TestCp2kConfig:
    def test_kpoints_mesh_valid(self):
        cfg = Cp2kConfig(kpoints_mesh=[4, 1, 4])
        assert cfg.kpoints_mesh == [4, 1, 4]

    def test_kpoints_mesh_none(self):
        cfg = Cp2kConfig(kpoints_mesh=None)
        assert cfg.kpoints_mesh is None

    def test_kpoints_mesh_invalid_length(self):
        with pytest.raises(ValidationError):
            Cp2kConfig(kpoints_mesh=[4, 1])

    def test_kpoints_mesh_zero_element(self):
        with pytest.raises(ValidationError):
            Cp2kConfig(kpoints_mesh=[4, 0, 4])

    def test_kpoints_mesh_negative(self):
        with pytest.raises(ValidationError):
            Cp2kConfig(kpoints_mesh=[-1, 1, 1])


class TestElementOverride:
    def test_defaults(self):
        ovr = ElementOverride()
        assert ovr.orb_basis is None
        assert ovr.potential is None
        assert ovr.ri_basis is None

    def test_all_fields(self):
        ovr = ElementOverride(orb_basis="TZV2P", potential="GTH-PBE-q3", ri_basis="RI_TZV2P")
        assert ovr.orb_basis == "TZV2P"
        assert ovr.potential == "GTH-PBE-q3"
        assert ovr.ri_basis == "RI_TZV2P"

    def test_partial(self):
        ovr = ElementOverride(orb_basis="DZVP")
        assert ovr.orb_basis == "DZVP"
        assert ovr.potential is None
        assert ovr.ri_basis is None


class TestGwConfigElementSettings:
    def test_empty_by_default(self):
        cfg = GwConfig()
        assert cfg.element_settings == {}

    def test_with_overrides(self):
        cfg = GwConfig(
            element_settings={
                "B": {"orb_basis": "DZVP-MOLOPT-PBE-GTH-q3", "potential": "GTH-PBE-q3"},
                "N": {"ri_basis": "RI_TZV2P"},
            }
        )
        assert "B" in cfg.element_settings
        assert cfg.element_settings["B"].orb_basis == "DZVP-MOLOPT-PBE-GTH-q3"
        assert cfg.element_settings["B"].potential == "GTH-PBE-q3"
        assert cfg.element_settings["B"].ri_basis is None
        assert cfg.element_settings["N"].ri_basis == "RI_TZV2P"


class TestGwConfigCubeFiles:
    def test_default(self):
        cfg = GwConfig()
        assert "V_HARTREE_CUBE" in cfg.cube_files
        assert "E_DENSITY_CUBE" in cfg.cube_files

    def test_single_cube(self):
        cfg = GwConfig(cube_files=["V_HARTREE_CUBE"])
        assert cfg.cube_files == ["V_HARTREE_CUBE"]

    def test_empty_list(self):
        cfg = GwConfig(cube_files=[])
        assert cfg.cube_files == []

    def test_from_project_config(self):
        from aiida_gw.core.config import ProjectConfig

        cfg = ProjectConfig(gw={"cube_files": ["V_HARTREE_CUBE"]})
        assert cfg.gw.cube_files == ["V_HARTREE_CUBE"]


class _FakeConfigNode:
    """Mimics an AiiDA ``Dict`` node carrying the project config snapshot."""

    def __init__(self, data: dict):
        self._data = data

    def get_dict(self) -> dict:
        return self._data


class _FakeInputs:
    """Minimal stand-in for a ``ProcessInputs`` mapping."""

    def __init__(self, config: _FakeConfigNode | None = None):
        if config is not None:
            self.config = config

    def __contains__(self, key: str) -> bool:
        return key == "config" and hasattr(self, "config")


class TestConfigFromInputs:
    def test_snapshot_from_input(self):
        original = ProjectConfig(cp2k={"kpoints_mesh": [4, 1, 4]}, code_label="cp2k@rosi7")
        inputs = _FakeInputs(_FakeConfigNode(original.model_dump()))
        assert config_from_inputs(inputs) == original

    def test_input_takes_precedence_over_file(self, monkeypatch):
        def _boom():
            raise AssertionError("get_config() must not be called when config is an input")

        monkeypatch.setattr("aiida_gw.core.config.get_config", _boom)
        node = _FakeConfigNode(ProjectConfig().model_dump())
        assert config_from_inputs(_FakeInputs(node)) == ProjectConfig()

    def test_falls_back_to_file_when_absent(self, monkeypatch):
        sentinel = ProjectConfig(cp2k={"kpoints_mesh": [2, 1, 2]})
        monkeypatch.setattr("aiida_gw.core.config.get_config", lambda: sentinel)
        assert config_from_inputs(_FakeInputs()) is sentinel




class TestClusterSections:
    TOML = """
aiida_profile = "p"
default_cluster = "otus"
[clusters.otus]
code_label = "cp2k@otus"
[clusters.otus.metadata_options]
partition = "normal"
account = "a1"
[clusters.rosi]
code_label = "cp2k@rosi"
[clusters.rosi.metadata_options]
partition = "cpu-genoa-casus"
account = "casus"
max_wallclock_seconds = 7200
[gw]
orb_basis = "aug-TZVP-MOLOPT-GTH-tier-1"
"""

    def _write(self, tmp_path):
        path = tmp_path / "config.toml"
        path.write_text(self.TOML)
        return path

    def test_default_cluster(self, tmp_path, monkeypatch):
        from aiida_gw.core.config import load_config

        monkeypatch.delenv("AIIDA_GW_CLUSTER", raising=False)
        cfg = load_config(self._write(tmp_path))
        assert (cfg.cluster, cfg.code_label, cfg.metadata_options.partition) == ("otus", "cp2k@otus", "normal")

    def test_selected_cluster_shares_gw_settings(self, tmp_path, monkeypatch):
        from aiida_gw.core.config import load_config

        monkeypatch.setenv("AIIDA_GW_CLUSTER", "rosi")
        cfg = load_config(self._write(tmp_path))
        assert cfg.code_label == "cp2k@rosi"
        assert cfg.metadata_options.account == "casus"
        assert cfg.metadata_options.max_wallclock_seconds == 7200
        assert cfg.gw.orb_basis == "aug-TZVP-MOLOPT-GTH-tier-1"

    def test_unknown_cluster(self, tmp_path):
        import pytest

        from aiida_gw.core.config import load_config

        with pytest.raises(ValueError, match="not defined"):
            load_config(self._write(tmp_path), cluster="hemera")


def test_cluster_resource_classes_from_toml(tmp_path, monkeypatch):
    from aiida_gw.core.config import load_config

    monkeypatch.delenv("AIIDA_GW_CLUSTER", raising=False)
    path = tmp_path / "config.toml"
    path.write_text("""
default_cluster = "otus"
[clusters.otus.metadata_options]
num_mpiprocs_per_machine = 8
[[clusters.otus.resource_classes]]
name = "small"
max_sites = 10
[[clusters.otus.resource_classes]]
name = "large"
num_mpiprocs_per_machine = 48
exclusive = true
""")
    cfg = load_config(path)
    assert [rc.name for rc in cfg.resource_classes] == ["small", "large"]
    assert cfg.metadata_for(30).exclusive is True and cfg.metadata_for(30).num_mpiprocs_per_machine == 48
    assert cfg.metadata_for(3).num_mpiprocs_per_machine == 8
