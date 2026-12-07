"""Tests for pure builder functions and Cp2kBuilder."""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from aiida_gw.core.builders import (
    Cp2kBuilder,
    _classify_from_vectors,
    _is_cp2k_key,
    _strip_invalid_keys,
    dict_merge,
    get_config_file_section,
    get_cube_print_section,
    shipped_file_name,
)


class TestMetadataOptionsValidators:
    """Tests for MetadataOptions pydantic field validators."""

    def test_partition_valid(self):
        from aiida_gw.core.config import MetadataOptions
        for name in ("cpu-genoa", "gpu-a100", "debug", "compute", "cpu_gen6", "a_b"):
            opts = MetadataOptions(partition=name)
            assert opts.partition == name

    def test_partition_invalid_characters(self):
        from aiida_gw.core.config import MetadataOptions
        from pydantic import ValidationError

        for name in ("cpu genoa", "partition!", "queue@cluster", "part/queue"):
            with pytest.raises(ValidationError, match="Invalid partition name"):
                MetadataOptions(partition=name)

    def test_memory_format_valid(self):
        from aiida_gw.core.config import MetadataOptions
        for val in ("600G", "38400M", "128K", "1G", "512M", "600", "0", "38400"):
            opts = MetadataOptions(memory_per_machine=val)
            assert opts.memory_per_machine == val

    def test_memory_format_invalid_unit(self):
        from aiida_gw.core.config import MetadataOptions
        from pydantic import ValidationError

        for val in ("600X", "10GB", "8T", "12.5G"):
            with pytest.raises(ValidationError, match="must end with G/M/K|must be a number"):
                MetadataOptions(memory_per_machine=val)

    def test_memory_format_invalid_number(self):
        from aiida_gw.core.config import MetadataOptions
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="must be a number"):
            MetadataOptions(memory_per_machine="abcG")

    def test_partition_and_memory_none(self):
        from aiida_gw.core.config import MetadataOptions

        opts = MetadataOptions()
        assert opts.partition is None
        assert opts.memory_per_machine is None


class TestIsCp2kKey:
    def test_uppercase(self):
        assert _is_cp2k_key("FORCE_EVAL") is True
        assert _is_cp2k_key("BASIS_SET ORB") is True

    def test_underscore(self):
        assert _is_cp2k_key("_") is True

    def test_hash_prefix(self):
        assert _is_cp2k_key("### JOB_TYPE") is True

    def test_lowercase(self):
        assert _is_cp2k_key("basis_set") is False

    def test_mixed(self):
        assert _is_cp2k_key("Scf") is False

    def test_empty(self):
        assert _is_cp2k_key("") is False


class TestStripInvalidKeys:
    def test_flat_dict(self):
        d = {"FORCE_EVAL": 1, "scf": 2, "_": 3}
        _strip_invalid_keys(d)
        assert d == {"FORCE_EVAL": 1, "_": 3}

    def test_nested(self):
        d = {"FORCE_EVAL": {"DFT": {"scf": 1, "CUTOFF": 2}, "bad": 3}}
        _strip_invalid_keys(d)
        assert d == {"FORCE_EVAL": {"DFT": {"CUTOFF": 2}}}

    def test_empty_result(self):
        d = {"foo": 1, "bar": {"baz": 2}}
        _strip_invalid_keys(d)
        assert d == {}

    def test_all_valid(self):
        d = {"FORCE_EVAL": {"DFT": {"CUTOFF": 400}}, "### META": "x"}
        _strip_invalid_keys(d)
        assert d == {"FORCE_EVAL": {"DFT": {"CUTOFF": 400}}, "### META": "x"}


class TestDictMerge:
    def test_simple_merge(self):
        base = {"a": 1, "b": 2}
        merge = {"b": 3, "c": 4}
        dict_merge(base, merge)
        assert base == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"FORCE_EVAL": {"DFT": {"CUTOFF": 400}, "METHOD": "QS"}}
        merge = {"FORCE_EVAL": {"DFT": {"REL_CUTOFF": 50}}}
        dict_merge(base, merge)
        assert base == {"FORCE_EVAL": {"DFT": {"CUTOFF": 400, "REL_CUTOFF": 50}, "METHOD": "QS"}}

    def test_overwrite_nested(self):
        base = {"a": {"x": 1, "y": 2}}
        merge = {"a": {"y": 99}}
        dict_merge(base, merge)
        assert base == {"a": {"x": 1, "y": 99}}

    def test_merge_into_empty(self):
        base = {}
        merge = {"a": 1, "b": {"c": 2}}
        dict_merge(base, merge)
        assert base == {"a": 1, "b": {"c": 2}}

    def test_no_mutation_of_merge(self):
        base = {"a": 1}
        merge = {"a": 2}
        dict_merge(base, merge)
        assert merge == {"a": 2}  # unchanged


class TestGetCubePrintSection:
    def test_default_both_cubes(self):
        section = get_cube_print_section()
        assert "PRINT" in section
        dft_print = section["PRINT"]
        assert "V_HARTREE_CUBE" in dft_print
        assert "E_DENSITY_CUBE" in dft_print

    def test_sections_enabled(self):
        section = get_cube_print_section()
        for name in ("V_HARTREE_CUBE", "E_DENSITY_CUBE"):
            assert section["PRINT"][name]["_"] == "ON"
            assert section["PRINT"][name]["STRIDE"] == "1 1 1"

    def test_keys_survive_strip(self):
        section = get_cube_print_section()
        _strip_invalid_keys(section)
        assert section == get_cube_print_section()

    def test_mergeable_into_dft(self):
        dft = {"CUTOFF": 400}
        dict_merge(dft, get_cube_print_section())
        assert dft["PRINT"]["V_HARTREE_CUBE"]["_"] == "ON"

    def test_filter_to_single_cube(self):
        section = get_cube_print_section(["V_HARTREE_CUBE"])
        assert "PRINT" in section
        assert "V_HARTREE_CUBE" in section["PRINT"]
        assert "E_DENSITY_CUBE" not in section["PRINT"]

    def test_filter_empty_returns_empty_dict(self):
        section = get_cube_print_section([])
        assert section == {}

    def test_filter_with_unknown_cube_ignored(self):
        section = get_cube_print_section(["V_HARTREE_CUBE", "FAKE_CUBE"])
        assert "V_HARTREE_CUBE" in section["PRINT"]
        assert "FAKE_CUBE" not in section["PRINT"]


class TestConfigFileSection:
    """Tests for shipping the configured CP2K data files to the calculation directory."""

    @staticmethod
    def _gw_cfg(basis="", ri_basis="", potential=""):
        from aiida_gw.core.config import GwConfig

        return GwConfig(
            basis_set_file=basis,
            ri_basis_set_file=ri_basis,
            potential_file=potential,
            resolve_from_files=False,
            ri_ao_ratio=None,  # without AUTO_RI the RI basis file is needed and shipped
        )

    @staticmethod
    def _make_files(tmp_path, *names):
        paths = []
        for name in names:
            path = tmp_path / name
            path.write_text(f"# data for {name}\n")
            paths.append(str(path))
        return paths

    def test_ships_each_configured_file_under_its_name(self, tmp_path):
        basis, ri_basis, potential = self._make_files(
            tmp_path,
            "BASIS_GTH_MOLOPT_AUG_for_excited_states",
            "BASIS_GTH_MOLOPT_AUG_for_excited_states_RI",
            "GTH_SOC_POTENTIALS",
        )
        cfg = self._gw_cfg(basis=basis, ri_basis=ri_basis, potential=potential)
        # SinglefileData nodes require a profile; the key is what ends up in the input.
        with patch("aiida_gw.core.builders.SinglefileData", side_effect=lambda file: file):
            files = get_config_file_section(cfg)
        assert set(files) == {
            "BASIS_GTH_MOLOPT_AUG_for_excited_states",
            "BASIS_GTH_MOLOPT_AUG_for_excited_states_RI",
            "GTH_SOC_POTENTIALS",
        }

    def test_ri_file_not_shipped_with_auto_ri(self, tmp_path):
        from aiida_gw.core.config import GwConfig

        basis, ri_basis, potential = self._make_files(tmp_path, "BASIS", "BASIS_RI", "POT")
        cfg = GwConfig(basis_set_file=basis, ri_basis_set_file=ri_basis, potential_file=potential, resolve_from_files=False)
        with patch("aiida_gw.core.builders.SinglefileData", side_effect=lambda file: file):
            files = get_config_file_section(cfg)
        assert set(files) == {"BASIS", "POT"}

    def test_unreadable_path_is_not_shipped(self, tmp_path, caplog):
        basis, ri_basis = self._make_files(
            tmp_path,
            "BASIS_GTH_MOLOPT_AUG_for_excited_states",
            "BASIS_GTH_MOLOPT_AUG_for_excited_states_RI",
        )
        cfg = self._gw_cfg(
            basis=basis,
            ri_basis=ri_basis,
            potential="/cluster/only/GTH_SOC_POTENTIALS",
        )
        with patch("aiida_gw.core.builders.SinglefileData", side_effect=lambda file: file):
            with caplog.at_level(logging.WARNING, logger="aiida_gw.core.builders"):
                files = get_config_file_section(cfg)
        assert "GTH_SOC_POTENTIALS" not in files
        assert "not readable on this host" in caplog.text

    def test_no_configured_files_falls_back_to_standard_set(self):
        cfg = self._gw_cfg()
        sentinel = {"GTH_POTENTIALS": object()}
        with patch("aiida_gw.core.builders.get_file_section_qs", return_value=sentinel):
            assert get_config_file_section(cfg) is sentinel

    def test_shipped_name_is_bare(self):
        shipped = {"BASIS_MOLOPT": object()}
        assert shipped_file_name("/anywhere/BASIS_MOLOPT", shipped) == "BASIS_MOLOPT"
        assert shipped_file_name("BASIS_MOLOPT", shipped) == "BASIS_MOLOPT"

    def test_unshipped_name_keeps_configured_path(self):
        assert shipped_file_name("/cluster/only/GTH_POTENTIALS", {}) == "/cluster/only/GTH_POTENTIALS"


class TestClassifyFromVectors:
    def make_vec(self, x, y, z=0.0):
        return np.array([x, y, z], dtype=float)

    def test_square(self):
        a = self.make_vec(3.0, 0.0)
        b = self.make_vec(0.0, 3.0)
        assert _classify_from_vectors(a, b) == "square"

    def test_rectangular(self):
        a = self.make_vec(4.0, 0.0)
        b = self.make_vec(0.0, 2.0)
        assert _classify_from_vectors(a, b) == "rectangular"

    def test_hexagonal(self):
        a = self.make_vec(3.0, 0.0)
        b = self.make_vec(1.5, 2.598076211, 0.0)  # 60 deg, same length
        assert _classify_from_vectors(a, b) == "hexagonal"

    def test_oblique(self):
        a = self.make_vec(3.0, 0.0)
        b = self.make_vec(1.0, 2.0, 0.0)  # arbitrary angle
        assert _classify_from_vectors(a, b) == "oblique"


class TestCp2kBuilder:
    """Integration tests for Cp2kBuilder.build_scf_inputs and build_gw_inputs."""

    @pytest.fixture
    def mock_structure(self, structure_from_ase):
        """Minimal H2 molecule structure."""
        from ase import Atoms

        mol = Atoms("HH", positions=[(0, 0, 0), (0.74, 0, 0)], cell=[10, 10, 10], pbc=[True, True, True])
        return structure_from_ase(mol)

    @pytest.fixture
    def mock_code(self, cp2k_code):
        return cp2k_code

    @pytest.fixture
    def mock_config(self):
        from aiida_gw.core.config import Cp2kConfig, GwConfig, MetadataOptions, ProjectConfig

        metadata = MetadataOptions()
        cp2k_cfg = Cp2kConfig()
        gw_cfg = GwConfig(
            resolve_from_files=False,
            xc_functional="PBE",
        )
        return ProjectConfig(metadata_options=metadata, cp2k=cp2k_cfg, gw=gw_cfg)

    def test_build_scf_inputs_returns_builder(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_scf_inputs(
            structure=mock_structure,
            code=mock_code,
            protocol_section="single_point",
            protocol_name="protocol_SIRIUS.yml",
            kpoints_mesh=[2, 2, 2],
        )
        assert builder is not None
        assert hasattr(builder, "cp2k")
        assert builder.cp2k.code.uuid == mock_code.uuid
        assert builder.cp2k.structure is mock_structure

    def test_build_scf_inputs_sets_parameters(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_scf_inputs(
            structure=mock_structure,
            code=mock_code,
            protocol_section="single_point",
            protocol_name="protocol_SIRIUS.yml",
        )
        params = builder.cp2k.parameters.get_dict()
        assert "FORCE_EVAL" in params
        assert "GLOBAL" in params

    def test_build_scf_inputs_sets_retrieve_list(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_scf_inputs(
            structure=mock_structure,
            code=mock_code,
            protocol_section="single_point",
            protocol_name="protocol_SIRIUS.yml",
        )
        settings = builder.cp2k.settings.get_dict()
        retrieve_list = settings["additional_retrieve_list"]
        assert isinstance(retrieve_list, list)
        assert "aiida.out" in retrieve_list
        assert "aiida-BANDSTRUCTURE*" in retrieve_list
        assert "bandstructure_SCF_and_G0W0" in retrieve_list
        assert "DOS_PDOS_SCF.out" in retrieve_list

    def test_build_scf_inputs_kpoints_injected(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_scf_inputs(
            structure=mock_structure,
            code=mock_code,
            protocol_section="single_point",
            protocol_name="protocol_SIRIUS.yml",
            kpoints_mesh=[4, 4, 1],
        )
        params = builder.cp2k.parameters.get_dict()
        dft = params.get("FORCE_EVAL", {}).get("DFT", {})
        kp = dft.get("KPOINTS", {})
        assert "MONKHORST-PACK 4 4 1" in kp.get("SCHEME", "")

    def test_build_gw_inputs_returns_builder(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_gw_inputs(
            structure=mock_structure,
            code=mock_code,
        )
        assert builder is not None
        assert hasattr(builder, "cp2k")
        assert builder.cp2k.code.uuid == mock_code.uuid

    def test_build_gw_inputs_gw_section_present(self, mock_structure, mock_code, mock_config):
        builder = Cp2kBuilder(mock_config).build_gw_inputs(
            structure=mock_structure,
            code=mock_code,
        )
        params = builder.cp2k.parameters.get_dict()
        bs = params.get("FORCE_EVAL", {}).get("PROPERTIES", {}).get("BANDSTRUCTURE", {})
        assert "GW" in bs
        assert "NUM_TIME_FREQ_POINTS" in bs["GW"]
        assert "KPOINTS_W" in bs["GW"]


class TestRiRsGwInputs:
    """GW input for CP2K >= 2026.2: RI-RS + AUTO_RI, 2D layout with vacuum along Z."""

    @pytest.fixture
    def mos2(self, structure_from_ase):
        """MoS2 monolayer in the XY plane (benchmark geometry, c = 20 Å)."""
        from ase import Atoms

        a = 3.184
        cell = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]]
        atoms = Atoms(
            "MoSS",
            positions=[(0, 0, 10.0), (1.592, 0.919, 11.56), (1.592, 0.919, 8.44)],
            cell=cell,
            pbc=True,
        )
        return structure_from_ase(atoms)

    @pytest.fixture(autouse=True)
    def _code(self, cp2k_code):
        self.code = cp2k_code

    @staticmethod
    def _config(**gw):
        from aiida_gw.core.config import GwConfig, ProjectConfig

        gw.setdefault("resolve_from_files", False)
        gw.setdefault("xc_functional", "PBE")
        return ProjectConfig(gw=GwConfig(**gw))

    def _build(self, config, structure, **kwargs):
        builder = Cp2kBuilder(config).build_gw_inputs(structure=structure, code=self.code, **kwargs)
        return builder.cp2k.parameters.get_dict()

    @staticmethod
    def _gw(params):
        return params["FORCE_EVAL"]["PROPERTIES"]["BANDSTRUCTURE"]["GW"]

    def test_defaults_match_benchmark(self, mos2):
        params = self._build(self._config(), mos2)
        gw = self._gw(params)
        assert gw["AUTO_RI"] == {"RI_AO_RATIO": 4.0}
        assert gw["RI_RS"] == {"GRID_OPTIMIZATION": {"RS_AO_RATIO": 10.0}}
        assert gw["NUM_TIME_FREQ_POINTS"] == 30
        for key in ("EPS_FILTER", "REGULARIZATION_RI", "CUTOFF_RADIUS_RI", "MEMORY_PER_PROC"):
            assert key not in gw, key
        dft = params["FORCE_EVAL"]["DFT"]
        assert dft["POISSON"] == {"PERIODIC": "XY", "POISSON_SOLVER": "ANALYTIC"}
        assert dft["QS"]["METHOD"] == "GPW"
        assert dft["SCF"]["EPS_SCF"] == 1.0e-9
        assert params["FORCE_EVAL"]["SUBSYS"]["CELL"]["PERIODIC"] == "XY"

    def test_kmesh_and_kpoints_w_default_to_16x16(self, mos2):
        params = self._build(self._config(), mos2)
        assert params["FORCE_EVAL"]["DFT"]["KPOINTS"]["SCHEME"] == "MONKHORST-PACK 16 16 1"
        assert self._gw(params)["KPOINTS_W"] == "16 16 1"

    def test_explicit_kpoints_w_mesh(self, mos2):
        params = self._build(self._config(), mos2, kpoints_w_mesh=[8, 8, 1])
        assert self._gw(params)["KPOINTS_W"] == "8 8 1"

    def test_non_positive_kpoints_w_skips_keyword(self, mos2):
        params = self._build(self._config(kpoints_w_mesh=[-1, -1, -1]), mos2)
        assert "KPOINTS_W" not in self._gw(params)

    def test_config_values_written(self, mos2):
        cfg = self._config(
            ri_ao_ratio=3, rs_ao_ratio=8, num_time_freq=20, eps_filter=1e-9,
            regularization_ri=1e-3, memory_per_proc=16, qs_method="gapw",
        )
        params = self._build(cfg, mos2)
        gw = self._gw(params)
        assert gw["AUTO_RI"]["RI_AO_RATIO"] == 3
        assert gw["RI_RS"]["GRID_OPTIMIZATION"]["RS_AO_RATIO"] == 8
        assert gw["NUM_TIME_FREQ_POINTS"] == 20
        assert gw["EPS_FILTER"] == 1e-9
        assert gw["REGULARIZATION_RI"] == 1e-3
        assert gw["MEMORY_PER_PROC"] == 16
        assert params["FORCE_EVAL"]["DFT"]["QS"]["METHOD"] == "GAPW"

    def test_gw_extra_and_input_overrides(self, mos2):
        cfg = self._config(
            gw_extra={"ANALYTIC_CONTINUATION": "PADE", "RI_RS": {"TIKHONOV": 1e-4}},
            input_overrides={"FORCE_EVAL": {"DFT": {"SCF": {"MAX_SCF": 42}}}},
        )
        params = self._build(cfg, mos2)
        gw = self._gw(params)
        assert gw["ANALYTIC_CONTINUATION"] == "PADE"
        assert gw["RI_RS"] == {"GRID_OPTIMIZATION": {"RS_AO_RATIO": 10.0}, "TIKHONOV": 1e-4}
        assert params["FORCE_EVAL"]["DFT"]["SCF"]["MAX_SCF"] == 42

    def test_dos_soc_toggles(self, mos2):
        bs = self._build(self._config(dos=False, soc=False), mos2)["FORCE_EVAL"]["PROPERTIES"]["BANDSTRUCTURE"]
        assert "DOS" not in bs and "SOC" not in bs
        bs = self._build(self._config(), mos2)["FORCE_EVAL"]["PROPERTIES"]["BANDSTRUCTURE"]
        assert "DOS" in bs and "SOC" in bs

    def test_disable_auto_ri_and_grid_opt(self, mos2):
        gw = self._gw(self._build(self._config(ri_ao_ratio=None, rs_ao_ratio=None), mos2))
        assert "AUTO_RI" not in gw
        assert gw["RI_RS"] == {}

    def test_bandstructure_path_in_plane(self, mos2):
        bs_path = self._build(self._config(), mos2)["FORCE_EVAL"]["PROPERTIES"]["BANDSTRUCTURE"]["BANDSTRUCTURE_PATH"]
        assert bs_path["UNITS"] == "B_VECTOR"
        # 120 deg hexagonal cell: K = (1/3, 1/3); third coordinate (vacuum) is always 0
        assert bs_path["SPECIAL_POINT"][2].split() == ["K", "0.333333", "0.333333", "0.000000"]
        assert all(p.split()[3] == "0.000000" for p in bs_path["SPECIAL_POINT"])

    def test_no_ri_aux_and_no_ri_file_with_auto_ri(self, tmp_path):
        from aiida_gw.core.builders import basis_set_files, get_kinds_section_qs

        cfg = self._config(
            basis_set_file=str(tmp_path / "B"), ri_basis_set_file=str(tmp_path / "RI"), potential_file="P",
        ).gw
        assert basis_set_files(cfg) == [str(tmp_path / "B")]
        structure = MagicMock()
        from ase import Atoms
        structure.get_ase.return_value = Atoms("BN", positions=[(0, 0, 0), (1.4, 0, 0)])
        atom_data = {"basis_set": {"B": "ORB-B", "N": "ORB-N"}, "pseudopotential": {"B": "P-B", "N": "P-N"}}
        with patch("aiida_gw.core.builders._resolve_ri_for_element", return_value="RI-X") as ri:
            kinds = get_kinds_section_qs(structure, atom_data, gw_config=cfg)["FORCE_EVAL"]["SUBSYS"]["KIND"]
        ri.assert_not_called()
        assert all("BASIS_SET RI_AUX" not in k for k in kinds)

    def test_ri_file_used_without_auto_ri(self, tmp_path):
        from aiida_gw.core.builders import basis_set_files

        cfg = self._config(basis_set_file="B", ri_basis_set_file="RI", ri_ao_ratio=None).gw
        assert basis_set_files(cfg) == ["B", "RI"]


class TestBandstructurePathHexagonal60:
    def test_k_point_for_60_degree_cell(self):
        from aiida_gw.core.builders import get_bandstructure_path

        a = 2.5
        structure = MagicMock()
        structure.cell = [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20]]
        path = get_bandstructure_path(structure)
        assert path[2].split() == ["K", "0.333333", "0.666667", "0.000000"]


class TestGwConfigValidation:
    def test_xz_rejected_for_ri_rs(self):
        from pydantic import ValidationError

        from aiida_gw.core.config import GwConfig

        with pytest.raises(ValidationError, match="requires 'XY'"):
            GwConfig(cell_periodic="XZ")

    def test_auto_ri_requires_ri_rs(self):
        from pydantic import ValidationError

        from aiida_gw.core.config import GwConfig

        with pytest.raises(ValidationError, match="require ri_rs"):
            GwConfig(ri_rs=False)
        cfg = GwConfig(ri_rs=False, ri_ao_ratio=None, rs_ao_ratio=None, cell_periodic="xz")
        assert cfg.cell_periodic == "XZ" and not cfg.auto_ri


class TestRetrieveList:
    @staticmethod
    def _retrieve(cp2k_code, structure_from_ase, **gw):
        from ase import Atoms

        from aiida_gw.core.config import GwConfig, ProjectConfig

        cfg = ProjectConfig(gw=GwConfig(resolve_from_files=False, **gw))
        s = structure_from_ase(Atoms("HH", positions=[(0, 0, 0), (0.74, 0, 0)], cell=[10, 10, 10], pbc=True))
        b = Cp2kBuilder(cfg).build_gw_inputs(structure=s, code=cp2k_code, kpoints_mesh=[2, 2, 1])
        return b.cp2k.settings.get_dict()["additional_retrieve_list"]

    def test_wfn_restart_not_retrieved_by_default(self, cp2k_code, structure_from_ase):
        rl = self._retrieve(cp2k_code, structure_from_ase)
        assert "aiida-RESTART.kp" not in rl and "aiida-RESTART.kp.bak-1" not in rl
        assert "aiida-1.restart" in rl and "bandstructure_DFT" in rl

    def test_wfn_restart_opt_in(self, cp2k_code, structure_from_ase):
        rl = self._retrieve(cp2k_code, structure_from_ase, retrieve_wfn_restart=True)
        assert "aiida-RESTART.kp" in rl



class TestResourceClasses:
    @staticmethod
    def _cfg():
        from aiida_gw.core.config import MetadataOptions, ProjectConfig, GwConfig

        return ProjectConfig(
            metadata_options=MetadataOptions(num_mpiprocs_per_machine=8, cpus_per_task=4, memory_per_machine="250G",
                                             partition="normal", max_wallclock_seconds=3600),
            gw=GwConfig(resolve_from_files=False),
            resource_classes=[
                {"name": "small", "max_sites": 10},
                {"name": "large", "max_sites": 40, "num_mpiprocs_per_machine": 48, "memory_per_machine": "0", "exclusive": True},
                {"name": "huge", "num_machines": 2, "num_mpiprocs_per_machine": 48, "memory_per_machine": "0", "exclusive": True},
            ],
        )

    def test_class_selection(self):
        cfg = self._cfg()
        assert [cfg.resource_class_for(n).name for n in (3, 10, 11, 40, 41, 200)] == ["small", "small", "large", "large", "huge", "huge"]

    def test_small_keeps_base_options(self):
        opts = self._cfg().metadata_for(5).to_dict()
        assert opts["resources"] == {"num_machines": 1, "num_mpiprocs_per_machine": 8}
        assert "--exclusive" not in opts["custom_scheduler_commands"]
        assert "#SBATCH --mem=250G" in opts["custom_scheduler_commands"]

    def test_large_is_exclusive_full_memory(self):
        opts = self._cfg().metadata_for(24).to_dict()
        assert opts["resources"] == {"num_machines": 1, "num_mpiprocs_per_machine": 48}
        cmds = opts["custom_scheduler_commands"]
        assert "#SBATCH --exclusive" in cmds and "#SBATCH --mem=0" in cmds and "#SBATCH --partition=normal" in cmds
        assert "#SBATCH --cpus-per-task=4" in cmds and opts["max_wallclock_seconds"] == 3600

    def test_huge_uses_two_nodes(self):
        assert self._cfg().metadata_for(58).to_dict()["resources"]["num_machines"] == 2

    def test_no_classes_means_base_options(self):
        from aiida_gw.core.config import ProjectConfig

        cfg = ProjectConfig()
        assert cfg.metadata_for(100) == cfg.metadata_options

    def test_builder_applies_class(self, cp2k_code, structure_from_ase):
        from ase import Atoms

        cfg = self._cfg()
        atoms = Atoms("H24", positions=[(i % 6 * 1.2, i // 6 * 1.2, 10) for i in range(24)], cell=[8, 6, 20], pbc=True)
        b = Cp2kBuilder(cfg).build_gw_inputs(structure=structure_from_ase(atoms), code=cp2k_code, kpoints_mesh=[2, 2, 1])
        opts = b.cp2k.metadata.options
        assert opts["resources"]["num_mpiprocs_per_machine"] == 48
        assert "--exclusive" in opts["custom_scheduler_commands"]
        assert b.cp2k.metadata.description == "resource class large (24 atoms)"
