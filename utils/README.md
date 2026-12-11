# utils

Helper scripts for running and analysing the GW screening. Run them from the repository root
in the AiiDA environment; they load the profile named in `config.toml` (`aiida_profile`).
Every script has `--help`.

| Script | Use it to |
|:--|:--|
| `setup_profile.sh [PROFILE]` | create the PostgreSQL database and AiiDA profile (default `gw2d_cp2k`) |
| `setup_cluster.sh otus\|rosi [PROFILE]` | create the AiiDA computer and the CP2K code of a cluster, with the MPI binding/quoting it needs |
| `submit_batch.sh FILE GROUP [--cluster rosi]` | submit one HT batch (pre-check, confirmation, submission, log in `logs/`); refuses a group that already has workflows |
| `precheck_ht.py FILES` | before submitting: what will run or be skipped per JSON set, geometry check, resource classes, storage estimate |
| `dryrun_submit.py FILE --ids ...` | show the SLURM header and launch line `aiida-gw run` would generate (nothing is submitted) |
| `group_summary.py` | one line per group: how many workflows are ok/failed/running |
| `run_report.py --group G` | per run: failure reason (no_output/oom/timeout/scf/other), SLURM state, elapsed, peak memory, gaps, band-edge reliability |
| `resubmit.py --group G --reason ...` | list failures by reason and resubmit chosen ones with the current config/cluster |
| `extract_gw.py --group G --csv out.csv` | export results (all gaps, MC2D metadata, reliability, CP2K revision) |
| `reparse_excepted.py --pks ...` | rebuild outputs of CalcJobs that AiiDA marked Excepted although CP2K finished |

Typical batch cycle:

```bash
python utils/precheck_ht.py structures_pbev1_20261204/mc2d_2elements_1.json --exclude-magnetic
bash utils/submit_batch.sh structures_pbev1_20261204/mc2d_2elements_1.json gw2026_2el_1
python utils/group_summary.py --contains gw2026
python utils/run_report.py --group gw2026_2el_1 --failed-only
python utils/resubmit.py --group gw2026_2el_1 --reason no_output --to-group gw2026_2el_1 --dry-run
python utils/extract_gw.py --group gw2026_2el_1 --csv gw2026_2el_1.csv
verdi daemon stop && verdi storage maintain --full --compress && verdi daemon start   # free disk space
```

Old-campaign scripts are in [`legacy/`](legacy/) (unmaintained).
