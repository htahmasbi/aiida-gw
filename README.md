# aiida-gw

![Python Version](https://img.shields.io/badge/python-≥%203.10-blue)
![AiiDA Version](https://img.shields.io/badge/AiiDA-≥%202.5-orange)
[![CI](https://github.com/htahmasbi/aiida-gw/actions/workflows/ci.yml/badge.svg)](https://github.com/htahmasbi/aiida-gw/actions/workflows/ci.yml)

AiiDA plugin for CP2K GW workflows targeting 2D materials.

Requires CP2K >= 2026.2 (periodic RI-RS GW with `AUTO_RI`; validated with revision `d002a77`). 2D layers are placed in the XY plane with vacuum along Z.

Forked from [aiida-datagen](https://github.com/hmhoseini/aiida-datagen), refactored to focus on GW calculations with CP2K only.

## Installation

```bash
git clone https://github.com/htahmasbi/aiida-gw.git
cd aiida-gw
pip install -e .
```

## Configuration

Create a `.env` file or set environment variables.

| Variable | Default | Description |
| :--- | :---: | :--- |
| **AiiDA Core** | | |
| `AIIDA_PROFILE` | *Optional*, default `None` | AiiDA profile name |
| `CODE_LABEL` | `cp2k@localhost` | Code label for CP2K |
| **Cluster Resources** | | |
| `METADATA_OPTIONS__NUM_MACHINES` | `1` | Number of compute nodes |
| `METADATA_OPTIONS__NUM_MPIPROCS_PER_MACHINE` | `8` | MPI processes per node |
| `METADATA_OPTIONS__MAX_WALLCLOCK_SECONDS` | `36000` | Max wallclock time in seconds (10 hours) |
| `METADATA_OPTIONS__CPUS_PER_TASK` | *Optional* | CPUs per task ($\rightarrow$ `#SBATCH --cpus-per-task`) |
| `METADATA_OPTIONS__MEMORY_PER_MACHINE` | *Optional* | Memory per node (e.g., `600G` or `38400M` $\rightarrow$ `#SBATCH --mem`) |
| `METADATA_OPTIONS__PARTITION` | *Optional* | SLURM partition ($\rightarrow$ `#SBATCH --partition`) |
| **CP2K Physics** | | |
| `CP2K__CUTOFF` (and/or `GW__CUTOFF`) | `500` | CP2K plane-wave cutoff (Ry) |
| `CP2K__REL_CUTOFF` (and/or `GW__REL_CUTOFF`) | `50` | Relative cutoff (Ry) |
| `CP2K__KPOINTS_MESH` | *Optional* | Ground-state K-point mesh |
| `GW__VACUUM` | `20` | Vacuum gap (Å) |
| `GW__SUPERCELL` | *Optional* | Supercell dimensions ($x, y, z$) |
| `GW__KPOINTS_MESH` | *Optional* | GW step K-point mesh |
| `GW__KPOINTS_W_MESH` | *Optional* | GW KPOINTS_W mesh (default: same as the DFT k-mesh) |
| `GW__PERIODIC` | `XY` | Poisson solver periodicity (`XY` for 2D with vacuum along Z, `XYZ` for bulk) |
| `GW__POISSON_SOLVER` | `ANALYTIC` | Poisson solver (`ANALYTIC` for 2D slabs) |
| `GW__CELL_PERIODIC` | `XY` | Cell periodicity; periodic RI-RS GW requires `XY` or `XYZ` |
| `GW__QS_METHOD` | `GPW` | `GPW` or `GAPW` |
| `GW__RI_AO_RATIO` | `4` | `&AUTO_RI RI_AO_RATIO`; unset disables AUTO_RI (then `RI_AUX` from the RI basis file) |
| `GW__RS_AO_RATIO` | `10` | `&RI_RS/&GRID_OPTIMIZATION RS_AO_RATIO` |
| `GW__NUM_TIME_FREQ` | `30` | `NUM_TIME_FREQ_POINTS` |
| `GW__GW_EXTRA` / `GW__INPUT_OVERRIDES` | `{}` | Raw CP2K keywords merged into `&GW` / the whole input |
| **Files & Basis Sets** | | |
| `GW__RESOLVE_FROM_FILES` | `True` | Automatically resolve orbital/potential/RI from data files |
| `GW__ORB_BASIS` | `aug-SZV-MOLOPT-GTH-tier-1` or `-2` | Orbital basis set name |
| `GW__BASIS_SET_FILE` | `BASIS_GTH_MOLOPT_AUG_for_excited_states` | Primary orbital basis set file (cluster path) |
| `GW__RI_BASIS_SET_FILE` | `BASIS_GTH_MOLOPT_AUG_for_excited_states_RI` | RI basis set file; only used when AUTO_RI is off |
| `GW__POTENTIAL_FILE` | `POTENTIAL_UZH` or `GTH_POTENTIALS` | Potential file (cluster path) |
| `GW__RI_BASIS_ACCURACY_TARGET` | *Optional* | Numerical accuracy target for automated RI selection |
| `GW__CUBE_FILES` | `["V_HARTREE_CUBE"]` | Write `V_HARTREE_CUBE`,`E_DENSITY_CUBE`, or other cube files |

Alternatively, place a ``config.toml`` file in the project root, ``~/.config/aiida-gw/``,
or the current directory:

```toml
[metadata_options]
num_machines = 2
num_mpiprocs_per_machine = 64
max_wallclock_seconds = 86400
cpus_per_task = 8
memory_per_machine = "600G"
partition = "cpu-genoa"

[gw]
basis_set_file = "/path/to/BASIS_GTH_MOLOPT_AUG_for_excited_states"
ri_basis_set_file = "/path/to/BASIS_GTH_MOLOPT_AUG_for_excited_states_RI"
potential_file = "/path/to/POTENTIAL_UZH"
orb_basis = "aug-SZV-MOLOPT-GTH-tier-1"
resolve_from_files = true
ri_basis_accuracy_target = 1e-5
kpoints_distance = 0.145   # 16x16x1 for MoS2; KPOINTS_W defaults to the same mesh
ri_ao_ratio = 4
rs_ao_ratio = 10
vacuum = 20.0
supercell = [1, 1, 1]
periodic = "XY"
cell_periodic = "XY"
cube_files = ["V_HARTREE_CUBE", "E_DENSITY_CUBE"]  # empty [] to disable
```

## Usage

```bash
# Show configuration
aiida-gw config-show

# Run a single-point calculation
aiida-gw run --mode single-point --structure structure.cif --code cp2k@localhost

# Run a relaxation
aiida-gw run --mode relax --structure structure.cif --code cp2k@localhost

# Run GW calculation
aiida-gw run --mode gw --structure structure.cif --code cp2k@localhost --vacuum 20 --supercell 3,3,1

# Run GW with explicit k-points
aiida-gw run --mode gw --structure bn.cif --kpoints 6,1,6 --kpoints-w 6,1,6

# Fetch structures from MC2D via OPTIMADE (with element exclusion)
aiida-gw fetch --group mc2d_structures --max 10 --elements B,N
aiida-gw fetch --group gw_ready --max 50 --exclude-elements La,Ce,Pr,Nd,Pm,Sm,Eu,Gd,Tb,Dy,Ho,Er,Tm,Yb,Lu

# Save all MC2D structures grouped by element count into JSON files
aiida-gw fetch-json --output ./structures

# Run GW on OPTIMADE structures (auto-detects unsupported elements from data files)
aiida-gw run --mode gw --group mc2d_structures --code cp2k@localhost

# Run GW with explicit element exclusion
aiida-gw run --mode gw --group mc2d_structures --code cp2k@localhost --exclude-elements La,Ce,Pr

# Run GW with reading from JSON files
aiida-gw run --mode gw --code cp2k@localhost --elements As --max-structures 1 --json-files ./structure.json

# See G0W0 band-gaps 
aiida-gw results --run-group gw_test_runs
```

## Project Structure

```
aiida-gw/
├── aiida_gw/
│   ├── cli.py                  # Typer CLI entry point
│   ├── core/
│   │   ├── config.py           # Pydantic configuration
│   │   ├── builders.py         # CP2K input builder (protocol-driven)
│   │   ├── enums.py            # Calculation modes
│   │   ├── exceptions.py       # Custom exceptions
│   │   └── logging.py          # Python logging setup
│   ├── codes/
│   │   └── cp2k/
│   │       ├── __init__.py     # Exports CP2K_FILES_PATH
│   │       ├── cp2k_parsers.py # AiiDA output parsers
│   │       ├── parsers.py      # CP2K output parsing utilities
│   │       ├── data_reader.py  # CP2K data file reader (basis/potential/RI resolution)
│   │       └── cp2k_files/     # Protocol YAMLs, basis sets, pseudopotentials
│   ├── datasets/
│   │   ├── mc2d_optimade.py    # OPTIMADE structure fetcher
│   ├── transformations/
│   │   └── structures.py       # 2D structure helpers (vacuum, rotation, supercell)
│   └── workflows/
│       ├── single_point.py     # SinglePointWorkChain
│       ├── relaxation.py       # RelaxWorkChain
│       └── gw.py               # GwWorkChain
├── setup.json
└── README.md
```

## Workflows

- **SinglePointWorkChain** — Single-point energy/force calculation using `Cp2kBaseWorkChain`
- **RelaxWorkChain** — Geometry relaxation using `Cp2kBaseWorkChain`
- **GwWorkChain** — GW calculation (SCF → G0W0 (+SOC) in one CP2K run) with structure preparation (vacuum, supercell)

## License

MIT

## Contact

h.tahmasb@gmail.com
