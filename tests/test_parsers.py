"""Tests for CP2K output parsing against real CP2K 2026.2 (rev d002a77) GW outputs.

Fixtures in ``tests/data/cp2k_2026_2`` are trimmed excerpts of benchmark runs
(gw_benchmark_2d_20261201): MoS2 aug-DZ1 (stdout, DFT and SOC files) and
WS2 aug-TZ1 k-points 1 and 41 (G0W0 file with '*' and '*  m' row markers).
"""

from pathlib import Path

import numpy as np
import pytest

from aiida_gw.codes.cp2k.parsers import band_edge_flags, parse_cp2k_output_simple, read_bandstructure

DATA = Path(__file__).parent / "data" / "cp2k_2026_2"


def _read(name):
    return (DATA / name).read_text()


class TestReadBandstructureXtp:
    def test_g0w0_file_keeps_all_kpoints(self):
        bs = read_bandstructure(_read("bandstructure_SCF_and_G0W0"))
        assert bs["kpoints"].shape == (2, 3)
        assert set(bs["eigenvalues"]) == {"DFT", "G0W0"}
        n_bands = bs["eigenvalues"]["G0W0"].shape[1]
        assert bs["eigenvalues"]["DFT"].shape == (2, n_bands)
        assert bs["flags"].shape == (2, n_bands)

    def test_row_markers_are_kept(self):
        bs = read_bandstructure(_read("bandstructure_SCF_and_G0W0"))
        flags = set(bs["flags"].ravel())
        assert "*" in flags
        assert "*m" in flags  # row ending in '*  m'
        assert "" in flags

    def test_values_exclude_markers(self):
        bs = read_bandstructure(_read("bandstructure_SCF_and_G0W0"))
        # First row of the WS2 file: "1 (occ) 1  -79.594 10.537 -40.084 -24.429 -84.712  *"
        assert bs["eigenvalues"]["DFT"][0, 0] == pytest.approx(-79.594)
        assert bs["eigenvalues"]["G0W0"][0, 0] == pytest.approx(-84.712)

    def test_n_occupied(self):
        assert read_bandstructure(_read("bandstructure_DFT"))["n_occupied"] == 13
        assert read_bandstructure(_read("bandstructure_SCF_and_G0W0_plus_SOC"))["n_occupied"] == 26

    def test_dft_file_with_spin_on_own_line(self):
        bs = read_bandstructure(_read("bandstructure_DFT"))
        assert bs["kpoints"].shape == (2, 3)
        assert set(bs["eigenvalues"]) == {"DFT"}
        assert bs["eigenvalues"]["DFT"][0, 0] == pytest.approx(-68.311)

    def test_soc_levels_are_named_with_soc(self):
        bs = read_bandstructure(_read("bandstructure_SCF_and_G0W0_plus_SOC"))
        assert set(bs["eigenvalues"]) == {"DFT+SOC", "G0W0+SOC"}

    def test_legacy_dat_format_still_parsed(self):
        content = "# KPOINT: 0.0 0.0 0.0\n# SET: 1 SPIN: 1\n-1.0\n2.0\n# KPOINT: 0.5 0.0 0.0\n-1.5\n2.5\n"
        bs = read_bandstructure(content)
        assert bs["eigenvalues"]["spin_1"].tolist() == [[-1.0, 2.0], [-1.5, 2.5]]
        assert "flags" not in bs


class TestBandEdgeFlags:
    def test_edges_and_flags(self):
        ev = np.array([[-2.0, -1.0, 1.0, 2.0], [-2.5, -0.5, 1.5, 3.0]])
        flags = np.array([["", "", "", ""], ["", "*", "", ""]], dtype=object)
        edges = band_edge_flags(ev, flags, n_occupied=2)
        assert edges["vbm"] == -0.5 and edges["k_index_vbm"] == 1
        assert edges["cbm"] == 1.0 and edges["k_index_cbm"] == 0
        assert edges["vbm_flag"] == "*"
        assert edges["edges_reliable"] is False

    def test_invalid_occupation_returns_none(self):
        assert band_edge_flags(np.zeros((1, 2)), None, n_occupied=None) is None
        assert band_edge_flags(np.zeros((1, 2)), None, n_occupied=2) is None


@pytest.fixture(scope="module")
def result():
    return parse_cp2k_output_simple(_read("aiida.out"))


class TestStdout:
    def test_version_and_revision(self, result):
        assert result["cp2k_version"] == "CP2K version 2026.2 (Development Version)"
        assert result["cp2k_revision"] == "d002a77"

    @pytest.mark.parametrize(
        "key, value",
        [
            ("scf_gap_indirect", 1.685),
            ("scf_soc_gap_indirect", 1.621),
            ("g0w0_vbm", -5.862),
            ("g0w0_cbm", -3.391),
            ("g0w0_gap_indirect", 2.471),
            ("g0w0_gap_direct", 2.471),
            ("hf_cbm", -0.109),  # line without ':' after '(eV)'
            ("g0w0_soc_gap_indirect", 2.391),
        ],
    )
    def test_band_gaps(self, result, key, value):
        assert result[key] == pytest.approx(value)

    def test_ac_stats(self, result):
        stats = result["gw_ac_stats"]
        assert stats["unreliable"] == {"count": 33063, "total": 34744, "percent": 95.2}
        assert stats["multi_solution"]["count"] == 0
        assert stats["pade_fallback"]["percent"] == 91.5
        assert stats["reliable"]["count"] == 1681

    def test_reorder_warning(self, result):
        assert result["gw_reorders_occupied_levels"] is True
