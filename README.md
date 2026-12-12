# aiida-gw

![Python Version](https://img.shields.io/badge/python-≥%203.10-blue)
![AiiDA Version](https://img.shields.io/badge/AiiDA-≥%202.5-orange)
[![CI](https://github.com/htahmasbi/aiida-gw/actions/workflows/ci.yml/badge.svg)](https://github.com/htahmasbi/aiida-gw/actions/workflows/ci.yml)

AiiDA workflows for high-throughput G0W0 (+SOC) band gaps of 2D materials with CP2K.

- **CP2K:** master ≥ `cacc660a7e` (2026-12-08) periodic RI-RS GW with `AUTO_RI` (AUTO_RI fix #6775).
  DFT ground state, G0W0, G0W0+SOC, DOS and band structures come from one CP2K run.
- **Structures:** 2D materials from the Materials Cloud MC2D database (pbe-v1), layers placed
  in the XY plane with vacuum along Z.
- **Clusters:** several SLURM clusters (here otus and rosi) from one configuration; resources
  are chosen automatically from the structure size.
- **Settings:** aug-TZVP-MOLOPT-GTH-tier-1, GPW, `RI_AO_RATIO 3`, `RS_AO_RATIO 10`, k-mesh
  density 0.145 Å⁻¹ (16×16 for MoS2). The choice is based on the benchmark in
  [cp2k-gw-2d-rirs-benchmark](https://github.com/htahmasbi/cp2k-gw-2d-rirs-benchmark).

Forked from [aiida-datagen](https://github.com/hmhoseini/aiida-datagen).

## Installation

```bash
git clone https://github.com/htahmasbi/aiida-gw.git
cd aiida-gw
pip install -e .
```

One-time AiiDA setup (PostgreSQL + RabbitMQ required), then the computers and codes:

```bash
bash utils/setup_profile.sh gw2d_cp2k
bash utils/setup_cluster.sh otus
bash utils/setup_cluster.sh rosi
```

## Configuration: `config.toml`

All settings live in `config.toml` (searched in the current directory, the repository root, and
`~/.config/aiida-gw/`); `aiida-gw config-show` prints the resolved values. Main blocks:

```toml
aiida_profile = "gw2d_cp2k"
default_cluster = "otus"                 # select another with: aiida-gw --cluster rosi ...

[clusters.otus]
code_label = "cp2k-d002a77@otusl"
[clusters.otus.metadata_options]         # base resources (also the "small" class)
num_mpiprocs_per_machine = 8
cpus_per_task = 4
memory_per_machine = "250G"
partition = "normal"
account = "hpc-prf-nniap"

[[clusters.otus.resource_classes]]       # first match by number of atoms wins
name = "small"
max_sites = 10
[[clusters.otus.resource_classes]]
name = "large"                           # 11-40 atoms: one exclusive node, all cores and memory
max_sites = 40
num_mpiprocs_per_machine = 48
exclusive = true
memory_per_machine = "0"
[[clusters.otus.resource_classes]]
name = "huge"                            # > 40 atoms: two exclusive nodes
num_machines = 2
num_mpiprocs_per_machine = 48
exclusive = true
memory_per_machine = "0"

[gw]                                     # physics, shared by all clusters
orb_basis = "aug-TZVP-MOLOPT-GTH-tier-1"
kpoints_distance = 0.145                 # 1/Å incl. 2π; KPOINTS_W = same mesh unless set
ri_ao_ratio = 3                          # &AUTO_RI (no RI_AUX basis file needed)
rs_ao_ratio = 10                         # &RI_RS/&GRID_OPTIMIZATION
qs_method = "GPW"
cutoff = 500
rel_cutoff = 100
eps_scf = 1.0e-8
vacuum = 20.0                            # cell length along Z ...
min_vacuum_gap = 12.0                    # ... at least layer thickness + 12 Å
cube_files = ["V_HARTREE_CUBE"]
basis_set_file = "/path/to/BASIS_GTH_MOLOPT_AUG_for_excited_states_fixed"
potential_file = "/path/to/GTH_SOC_POTENTIALS"
# any other CP2K keyword: [gw.gw_extra] (merged into &GW) or [gw.input_overrides]
```

The basis and potential files are read on the submitting machine and copied into every
calculation directory, so the stored provenance contains them.

## Usage

```bash
# 1. Fetch MC2D pbe-v1 structures (with PBE gaps, magnetic state, MC2D ids) into JSON files
aiida-gw fetch-pbev1 --nelements 2 --min-band-gap 0.05 --include-unknown-gap \
    --structures-per-file 50 --output structures_pbev1_20261204 \
    --overview-json structures_pbev1_20261204/overview.json \
    --structure-uuids-json structures_pbev1_20261204/uuids.json

# 2. Check what will run (supported elements, sizes/resource classes, storage)
python utils/precheck_ht.py structures_pbev1_20261204/mc2d_2elements_1.json --exclude-magnetic

# 3. Submit a batch into a group (otus by default; add --cluster rosi for rosi)
aiida-gw run --mode gw --json-files structures_pbev1_20261204/mc2d_2elements_1.json \
    --exclude-magnetic --max-structures 100 --run-group gw2026_2el_1

# 4. Monitor, resubmit, export
python utils/group_summary.py --contains gw2026
python utils/run_report.py --group gw2026_2el_1 --failed-only
python utils/resubmit.py --group gw2026_2el_1 --reason no_output --to-group gw2026_2el_1 --dry-run
python utils/extract_gw.py --group gw2026_2el_1 --csv gw2026_2el_1.csv
```

A single structure file (CIF, POSCAR, ...) can be run with
`aiida-gw run --mode gw --structure file.cif --run-group <group>`.

Structures with elements not covered by the basis/potential files and open-shell structures
(odd electron count) are skipped automatically; `--exclude-magnetic` also skips entries that are
ferro-/antiferromagnetic in MC2D (the GW runs are closed-shell).

See [`utils/README.md`](utils/README.md) for all helper scripts.

## Results

Each `GwWorkChain` stores `output_parameters` with, among others:

- `scf_*`, `scf_soc_*`, `g0w0_*`, `g0w0_soc_*`, `hf_*`: `vbm`, `cbm`, `gap_indirect`, `gap_direct` (eV)
- `bandstructure_{dft,dft_soc,g0w0,g0w0_soc}`: k-points and eigenvalues along the band path
- `g0w0_band_edges`, `g0w0_soc_band_edges`: band edges and whether the analytic continuation
  flagged them unreliable (`*`/`m` markers of CP2K)
- `gw_ac_stats`: CP2K's analytic-continuation statistics; `cp2k_revision`
- `scf_dos`, `g0w0_dos`, `scf_soc_dos`, `g0w0_soc_dos`

The input structure carries the MC2D metadata as extras (`mc2d_id`, `band_gap` = PBE gap from
MC2D, `magnetic_state`, `structure_uuid`).

## Notes for running on HPC

- **Memory:** CP2K's RI-RS GW sizes its buffers from the node-wide free memory and ignores
  `MEMORY_PER_PROC`. On shared nodes larger cells are then killed for exceeding the job's memory,
  which is why the `large`/`huge` resource classes use exclusive nodes.
- **MPI on rosi:** ranks must be pinned (`--map-by ppr:<ranks>:node:PE=<threads> --bind-to core`,
  ~12x faster; `setup_cluster.sh` sets this up). The binding only works reliably on exclusive nodes
  (on shared nodes OpenMPI can refuse the core set SLURM hands out), and `srun --mpi=pmix` hangs with
  the current OpenMPI, so all rosi resource classes use exclusive nodes with 24 MPI x 8 OpenMP.
- **Network:** AiiDA needs a stable ssh connection to the clusters. If the connection drops, AiiDA
  pauses the affected calculations after 5 failed attempts; resume them with
  `verdi process play --all` once the connection is back.
- **Disk:** each run stores ~10–60 MB (mostly the Hartree cube). Compress the repository
  regularly: `verdi daemon stop && verdi storage maintain --full --compress && verdi daemon start`.

## Project structure

```
aiida_gw/
├── cli.py                     # aiida-gw command line (fetch-pbev1, run, results, config-show)
├── core/
│   ├── config.py              # config.toml model: clusters, resource classes, GW settings
│   └── builders.py            # CP2K GW input builder (protocol + config)
├── codes/cp2k/
│   ├── parsers.py             # CP2K output / band-structure / DOS parsing
│   ├── cp2k_parsers.py        # AiiDA parser
│   ├── data_reader.py         # basis/potential file lookup
│   └── cp2k_files/protocol_GW.yml
├── datasets/mc2d_pbev1.py     # MC2D pbe-v1 fetcher
├── transformations/structures.py  # 2D layer preparation (XY plane, vacuum along Z)
└── workflows/gw.py            # GwWorkChain
utils/                         # setup, pre-check, monitoring, resubmission, export
tests/
```

## License

MIT

## Contact

h.tahmasb@gmail.com
