# Legacy scripts (pre-2026.2 campaign, unmaintained)

These scripts belong to the GW campaign run with the old CP2K GW code (XZ layout, RI_AUX basis,
AiiDA profile `cp2k_gw`, groups `gw_runs_2el*` / `gw_runs_3el*`). That profile was archived on
2026-12-07 (`cp2k_gw_old_cp2k_20261207.aiida`) and its results are superseded: the old code had
geometry and RI problems (e.g. negative G0W0 gaps). They are kept for reference only; defaults,
group names and file formats refer to the old setup and are not updated.

| Script | Purpose (old campaign) |
|:--|:--|
| `analyze_scf450.py`, `list_scf450_with_formula_bandgap.py`, `summarize_scf450_by_mc2d_bg.py` | SCF-not-converged (exit 450) analyses |
| `classify_300s.py`, `check_charge_sloshing.py`, `list_original_gw_runs.py` | failure classification of old runs |
| `resubmit_neg_gap_kdenser.py` | resubmit negative-gap runs with denser k |
| `dedup_links.py` | clean duplicate links from the daemon double-execution bug |
| `annotate_mc2d_bandgaps.py`, `fetch_mc2d_bandgaps*.py` | crosswalk old MC2D/OPTIMADE records to pbe-v1 ids and gaps (now built into `aiida-gw fetch-pbev1`) |
| `make_2el_bandgap_table.py`, `make_gw_mc2d_table.py`, `prepare_gw_report.py` | old result tables and report |
| `plot_gw_gaps_*.py` | old gap plots |
| `extract.py` | MD training-data extraction from the aiida-datagen origin |

Current tools are in `utils/` (see `utils/README.md`).
