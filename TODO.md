# TODO

## HT screening (CP2K 2026.2 RI-RS GW, profile `gw2d_cp2k`)

- [x] Port input/parser to RI-RS GW with AUTO_RI; XY layout; validated against the benchmark (MoS2: 2.422 / 2.342 eV)
- [x] New profile `gw2d_cp2k`; old profile archived (`cp2k_gw_old_cp2k_20261207.aiida` on rosi /bigdata) and deleted
- [x] otus + rosi computers/codes; per-cluster config and size-dependent resource classes
- [x] Pilot on 12 structures (3-58 atoms): small cells OK; large cells need exclusive nodes (RI-RS GW ignores MEMORY_PER_PROC)
- [ ] Pilot rerun of the 6 large structures on exclusive nodes (GwWorkChains 448-489) → confirm and set walltimes per class
- [ ] rosi: MoS2 validation (GwWorkChain 325) and MPI/OpenMP layout test (`gw_layout_test_20261204`)
- [ ] HT batches: 2-element (~223 runs), 3-element (~590), later 4-6 elements (fetch with the cached `overview.json`)
- [ ] Decide on handling of G0W0 band edges flagged unreliable by the analytic continuation (question to CP2K developers)
- [ ] Magnetic (FM/AFM) and open-shell structures: currently skipped; needs spin-polarized GW support

## Code

- [ ] Dedup prepared `StructureData`: re-running `aiida-gw run` on the same JSON creates new prepared nodes; key on `mc2d_id` and skip structures already in the run group
- [ ] CI: install `aiida-core` + `aiida-cp2k` so `tests/test_builders.py` runs (it uses a temporary SQLite profile, no PostgreSQL/RabbitMQ needed)
- [ ] Simplify `get_kinds_section_qs` (override / resolve / YAML branches)
- [ ] Config validation: `periodic` vs `cell_periodic`, resource classes vs partition limits
- [ ] Add ruff configuration and run it in CI
