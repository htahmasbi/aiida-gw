from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class MetadataOptions(BaseModel):
    num_machines: int = Field(default=1, ge=1)
    num_mpiprocs_per_machine: int = Field(default=8, ge=1)
    max_wallclock_seconds: int = Field(default=36000, ge=60)
    withmpi: bool = True
    cpus_per_task: int | None = Field(
        default=None,
        ge=1,
        description="Number of CPUs per task. When set, passed to the scheduler as #SBATCH --cpus-per-task=.",
    )
    memory_per_machine: str | None = Field(
        default=None,
        description="Memory per node (e.g. \"600G\" or \"38400M\"). Passed to the scheduler as #SBATCH --mem=.",
    )
    partition: str | None = Field(
        default=None,
        description="SLURM partition (queue). When set, passed as #SBATCH --partition=.",
    )
    account: str | None = Field(
        default=None,
        description="SLURM accounting project for job charging. When set, passed as #SBATCH --account=.",
    )
    exclusive: bool = Field(
        default=False,
        description="Request whole nodes (#SBATCH --exclusive). Needed for larger RI-RS GW runs: CP2K "
        "sizes its buffers from the node-wide free memory, which is only correct on an exclusive node.",
    )

    @field_validator("partition")
    @classmethod
    def validate_partition(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                f"Invalid partition name {v!r} — only alphanumeric, "
                "dashes (-), and underscores (_) are allowed."
            )
        return v

    @field_validator("account")
    @classmethod
    def validate_account(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                f"Invalid account name {v!r} — only alphanumeric, "
                "dashes (-), and underscores (_) are allowed."
            )
        return v

    @field_validator("memory_per_machine")
    @classmethod
    def validate_memory_format(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            return v
        if v.isdigit():
            return v
        unit = v[-1].upper()
        if unit not in ("G", "M", "K"):
            raise ValueError(
                f"memory_per_machine must be a number (e.g. '38400' = MB) or end with G/M/K (e.g. '600G'), got {v!r}"
            )
        if not v[:-1].isdigit():
            raise ValueError(
                f"memory_per_machine must be a number (e.g. '38400' = MB) or end with G/M/K (e.g. '600G'), got {v!r}"
            )
        return v

    def memory_per_machine_gb(self) -> float | None:
        """``memory_per_machine`` in GB (plain number = MB, as for ``#SBATCH --mem``); None if unset or 0."""
        v = self.memory_per_machine
        if v is None:
            return None
        v = str(v).strip().upper()
        factor = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}.get(v[-1], None)
        number = float(v[:-1]) if factor else float(v)
        gb = number * (factor if factor else 1e-3)
        return gb if gb > 0 else None

    def to_dict(self) -> dict:
        result: dict[str, Any] = {
            "resources": {
                "num_machines": self.num_machines,
                "num_mpiprocs_per_machine": self.num_mpiprocs_per_machine,
            },
            "max_wallclock_seconds": self.max_wallclock_seconds,
            "withmpi": self.withmpi,
        }
        scheduler_lines = []
        if self.cpus_per_task is not None:
            scheduler_lines.append(f"#SBATCH --cpus-per-task={self.cpus_per_task}")
        if self.memory_per_machine is not None:
            scheduler_lines.append(f"#SBATCH --mem={self.memory_per_machine}")
        if self.partition:
            scheduler_lines.append(f"#SBATCH --partition={self.partition}")
        if self.account:
            scheduler_lines.append(f"#SBATCH --account={self.account}")
        if self.exclusive:
            scheduler_lines.append("#SBATCH --exclusive")
        if scheduler_lines:
            result["custom_scheduler_commands"] = "\n".join(scheduler_lines) + "\n"
        return result


class Cp2kScfConfig(BaseModel):
    max_scf: int = Field(default=200, ge=1)
    eps_scf: float = Field(default=1e-6, gt=0)
    mixing_alpha: float = Field(default=0.2)
    mixing_beta: float = Field(default=0.8)
    mixing_nbroyden: int = Field(default=10)


class Cp2kConfig(BaseModel):
    cutoff: int = Field(default=400, ge=0)
    rel_cutoff: int = Field(default=50, ge=0)
    kpoints_mesh: list[int] | None = Field(
        default=None,
        description="Explicit k-point mesh (e.g. [4,1,4]). When set, overrides kpoints_distance.",
    )
    kpoints_distance: float | None = Field(
        default=None,
        description="Target k-point mesh density (1/Å). Overrides protocol kpoints_distance.",
    )
    basis_set_file: str = "BASIS_MOLOPT"
    potential_file: str = "GTH_POTENTIALS"
    scf: Cp2kScfConfig = Field(default_factory=Cp2kScfConfig)

    @field_validator("kpoints_mesh")
    @classmethod
    def validate_kpoints_mesh(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return v
        if len(v) != 3:
            raise ValueError("kpoints_mesh must have exactly 3 elements")
        if any(x <= 0 for x in v):
            raise ValueError("kpoints_mesh elements must be positive")
        return v


class ElementOverride(BaseModel):
    orb_basis: str | None = Field(
        default=None,
        description="Orbital basis set name for this element (overrides auto-resolution)",
    )
    potential: str | None = Field(
        default=None,
        description="Pseudopotential name for this element (overrides auto-resolution)",
    )
    ri_basis: str | None = Field(
        default=None,
        description="RI auxiliary basis name for this element (overrides auto-resolution)",
    )


class GwConfig(BaseModel):
    kpoints_mesh: list[int] | None = Field(
        default=None,
        description="Explicit k-point mesh for GW DFT (e.g. [6,1,6]). When set, overrides kpoints_distance.",
    )
    kpoints_w_mesh: list[int] | None = Field(
        default=None,
        description="Explicit k-point mesh for GW correction (KPOINTS_W). When set, overrides kpoints_w_distance.",
    )
    kpoints_distance: float | None = Field(
        default=None,
        description="Target k-point mesh density (1/Å) for GW DFT. Overrides protocol kpoints_distance.",
    )
    kpoints_w_distance: float | None = Field(
        default=None,
        description="Target k-point mesh density (1/Å) for GW correction (KPOINTS_W). Overrides protocol kpoints_w_distance.",
    )
    periodic: str = Field(
        default="XY",
        description="Periodicity for the Poisson solver (DFT.POISSON.PERIODIC). "
        "\"XY\" for 2D materials (vacuum along Z), \"XYZ\" for bulk.",
    )
    cell_periodic: str = Field(
        default="XY",
        description="Cell periodicity (SUBSYS.CELL.PERIODIC). RI-RS GW in CP2K >= 2026.2 "
        "requires \"XY\" (2D, vacuum along Z) or \"XYZ\".",
    )
    poisson_solver: str = Field(
        default="ANALYTIC",
        description="DFT.POISSON.POISSON_SOLVER. \"ANALYTIC\" for 2D slabs with PERIODIC XY.",
    )
    qs_method: str = Field(default="GPW", description="QS.METHOD (GPW or GAPW).")
    cutoff: int = Field(default=600, ge=50)
    rel_cutoff: int = Field(default=100, ge=0)
    eps_default: float | None = Field(
        default=None,
        description="QS.EPS_DEFAULT override. When None, the protocol YAML value is used.",
    )
    eps_pgf_orb: float | None = Field(
        default=None,
        description="QS.EPS_PGF_ORB override. When None, the protocol YAML value is used.",
    )
    eps_scf: float | None = Field(
        default=None,
        description="SCF.EPS_SCF override. When None, the protocol YAML value is used.",
    )
    max_scf: int | None = Field(
        default=None,
        description="SCF.MAX_SCF override. When None, the protocol YAML value is used.",
    )
    mixing_alpha: float | None = Field(
        default=None,
        description="MIXING.ALPHA override. When None, the protocol YAML value is used.",
    )
    mixing_beta: float | None = Field(
        default=None,
        description="MIXING.BETA override. When None, the protocol YAML value is used.",
    )
    mixing_nbroyden: int | None = Field(
        default=None,
        description="MIXING.NBROYDEN override. When None, the protocol YAML value is used.",
    )
    # --- GW section (&PROPERTIES/&BANDSTRUCTURE/&GW). None = not written, CP2K default applies.
    num_time_freq: int = Field(default=30, ge=1, description="GW.NUM_TIME_FREQ_POINTS")
    memory_per_proc: float | None = Field(
        default=None,
        gt=0,
        description="GW.MEMORY_PER_PROC in GB, written only when set. Note: CP2K's RI-RS GW ignores it "
        "and detects the node-wide free memory instead; use exclusive nodes for large systems.",
    )
    eps_filter: float | None = Field(default=None, gt=0, description="GW.EPS_FILTER (CP2K default 1e-8).")
    regularization_ri: float | None = Field(
        default=None,
        gt=0,
        description="GW.REGULARIZATION_RI (CP2K default 1e-4 for periodic RI-RS GW).",
    )
    cutoff_radius_ri: float | None = Field(
        default=None,
        gt=0,
        description="GW.CUTOFF_RADIUS_RI (Å). Not used by periodic RI-RS GW; kept for non-RI-RS runs.",
    )
    ri_rs: bool = Field(default=True, description="Enable &RI_RS (real-space RI); required by AUTO_RI.")
    ri_ao_ratio: float | None = Field(
        default=4.0,
        gt=0,
        description="AUTO_RI.RI_AO_RATIO. When set, CP2K optimizes the RI basis itself and no "
        "RI_AUX basis file/kinds are used. None disables AUTO_RI (RI_AUX from ri_basis_set_file).",
    )
    rs_ao_ratio: float | None = Field(
        default=10.0,
        gt=0,
        description="RI_RS.GRID_OPTIMIZATION.RS_AO_RATIO. None disables grid optimization.",
    )
    gw_extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Extra CP2K keywords/subsections merged verbatim into &GW, e.g. "
        "{ANALYTIC_CONTINUATION = \"PADE\", RI_RS = {TIKHONOV = 1e-4}}.",
    )
    input_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="CP2K input dict merged last into the full input (keys as in the protocol YAML, "
        "e.g. {FORCE_EVAL = {DFT = {SCF = {EPS_SCF = 1e-9}}}}).",
    )
    retrieve_wfn_restart: bool = Field(
        default=False,
        description="Also retrieve the binary wavefunction restarts aiida-RESTART.kp(.bak-1) into the "
        "AiiDA repository (~60 MB each for a 3-atom cell). Off: they stay on the remote only.",
    )
    dos: bool = Field(default=True, description="Write &BANDSTRUCTURE/&DOS (DOS_PDOS_*.out files).")
    soc: bool = Field(default=True, description="Write &BANDSTRUCTURE/&SOC (needs SOC potentials).")
    vacuum: float = Field(default=20.0, ge=5.0, description="Cell length along Z (Å) for 2D layers.")
    min_vacuum_gap: float = Field(
        default=12.0,
        ge=0.0,
        description="Minimum empty space (Å) between periodic images of the layer; the cell length "
        "along Z is max(vacuum, layer thickness + min_vacuum_gap). 0 disables.",
    )
    supercell: list[int] = Field(default_factory=lambda: [3, 3, 1])
    bs_npoints: int = Field(default=20, ge=1)
    basis_set_file: str = Field(
        default="BASIS_GTH_MOLOPT_AUG_for_excited_states",
        description="Path to the augmented basis set file on the submitting host. "
        "It is shipped to the calculation directory and referenced by file name in the CP2K input.",
    )
    ri_basis_set_file: str = Field(
        default="BASIS_GTH_MOLOPT_AUG_for_excited_states_RI",
        description="Path to the RI auxiliary basis set file on the submitting host. "
        "It is shipped to the calculation directory and referenced by file name in the CP2K input.",
    )
    potential_file: str = Field(
        default="POTENTIAL_UZH",
        description="Path to the CP2K potential file on the submitting host. "
        "It is shipped to the calculation directory and referenced by file name in the CP2K input.",
    )
    orb_basis: str = Field(default="aug-SZV-MOLOPT-GTH-tier-1")
    resolve_from_files: bool = Field(
        default=True,
        description="Resolve orbital/potential/RI from data files instead of YAML atom_data",
    )
    ri_basis_accuracy_target: float | None = Field(
        default=None,
        description="Target accuracy for RI basis selection. Picks entry closest to this error. None = most accurate (smallest error)",
    )
    ri_basis: str | None = None
    potential: str | None = None
    xc_functional: str | None = Field(
        default=None,
        description="XC functional name for potential selection (e.g. \"PBE\", \"OLYP\"). "
        "When set, overrides the XC functional from the protocol YAML when resolving "
        "potential names from the potential file.",
    )
    element_settings: dict[str, ElementOverride] = Field(
        default_factory=dict,
        description="Per-element overrides for basis set, potential, and RI auxiliary basis. "
        "Keys are element symbols (e.g. 'B', 'N'), values are ElementOverride with optional orb_basis, potential, ri_basis.",
    )
    cube_files: list[str] = Field(
        default_factory=lambda: ["V_HARTREE_CUBE", "E_DENSITY_CUBE"],
        description="List of CP2K PRINT cube-section names to write and retrieve. "
        "Common values: 'V_HARTREE_CUBE' (Hartree potential for band alignment), "
        "'E_DENSITY_CUBE' (total charge density, large). "
        "Empty list disables all cube output.",
    )

    @field_validator("periodic", "cell_periodic", "poisson_solver", "qs_method")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @property
    def auto_ri(self) -> bool:
        """True when CP2K generates the RI basis itself (no RI_AUX kinds / RI file needed)."""
        return self.ri_rs and self.ri_ao_ratio is not None

    @model_validator(mode="after")
    def _check_ri_rs(self) -> "GwConfig":
        if not self.ri_rs:
            if self.ri_ao_ratio is not None or self.rs_ao_ratio is not None:
                raise ValueError("ri_ao_ratio (AUTO_RI) and rs_ao_ratio (GRID_OPTIMIZATION) require ri_rs = true")
        elif self.cell_periodic not in ("XY", "XYZ"):
            raise ValueError(
                f"cell_periodic = {self.cell_periodic!r}: periodic RI-RS GW in CP2K requires 'XY' "
                "(2D, vacuum along Z) or 'XYZ'"
            )
        return self


class ResourceClass(BaseModel):
    """Scheduler resources for structures up to ``max_sites`` atoms (``None`` = no upper limit).

    All other keys override ``metadata_options`` (e.g. num_machines, num_mpiprocs_per_machine,
    cpus_per_task, memory_per_machine, exclusive, max_wallclock_seconds).
    """

    model_config = {"extra": "allow"}

    name: str = "default"
    max_sites: int | None = Field(default=None, ge=1)


class ProjectConfig(BaseSettings):
    model_config = {"env_nested_delimiter": "__", "extra": "ignore"}

    code_label: str = Field(default="cp2k@localhost")
    aiida_profile: str | None = None
    cluster: str | None = Field(default=None, description="Selected [clusters.<name>] section, if any.")
    resource_classes: list[ResourceClass] = Field(
        default_factory=list,
        description="Size-dependent scheduler resources, checked in order; the first class with "
        "nsites <= max_sites (or max_sites unset) overrides metadata_options.",
    )

    def resource_class_for(self, nsites: int) -> ResourceClass | None:
        for rc in self.resource_classes:
            if rc.max_sites is None or nsites <= rc.max_sites:
                return rc
        return None

    def metadata_for(self, nsites: int) -> MetadataOptions:
        """metadata_options with the overrides of the resource class matching *nsites* atoms."""
        rc = self.resource_class_for(nsites)
        if rc is None:
            return self.metadata_options
        overrides = rc.model_dump(exclude={"name", "max_sites"})
        return MetadataOptions.model_validate({**self.metadata_options.model_dump(), **overrides})
    cp2k: Cp2kConfig = Field(default_factory=Cp2kConfig)
    gw: GwConfig = Field(default_factory=GwConfig)
    metadata_options: MetadataOptions = Field(default_factory=MetadataOptions)


def _deep_merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path | None = None, cluster: str | None = None) -> ProjectConfig:
    """Load config.toml.

    ``[clusters.<name>]`` sections (e.g. code_label and metadata_options per HPC
    cluster) are merged over the top-level settings for the selected cluster:
    *cluster* argument > ``AIIDA_GW_CLUSTER`` environment variable > ``default_cluster``.
    """
    config_data: dict[str, Any] = {}

    if config_path is None:
        search_paths = [
            Path.cwd() / "config.toml",
            Path(__file__).parent.parent / "config.toml",
            Path.home() / ".config" / "aiida-gw" / "config.toml",
        ]
        for path in search_paths:
            if path.exists():
                config_path = path
                break

    if config_path and Path(config_path).exists():
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib

        with open(config_path, "rb") as f:
            config_data = tomllib.load(f)
        if "default" in config_data:
            defaults = config_data.pop("default")
            for k, v in defaults.items():
                config_data.setdefault(k, v)
        logger.info(f"Loaded configuration from {config_path}")

    clusters = config_data.pop("clusters", {}) or {}
    default_cluster = config_data.pop("default_cluster", None)
    name = cluster or os.environ.get("AIIDA_GW_CLUSTER") or default_cluster
    if name:
        if name not in clusters:
            raise ValueError(f"Cluster {name!r} not defined in config.toml; available: {sorted(clusters)}")
        _deep_merge(config_data, clusters[name])
        config_data["cluster"] = name

    return ProjectConfig(**config_data)


_config: ProjectConfig | None = None
_config_lock = threading.Lock()


def get_config() -> ProjectConfig:
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:  # double-check under lock
                _config = load_config()
    return _config


def reset_config() -> None:
    global _config
    with _config_lock:
        _config = None


def config_from_inputs(inputs) -> ProjectConfig:
    """Resolve the run configuration for a workchain from its inputs.

    When the ``config`` input is present it carries a snapshot captured by the
    submitting process (the CLI), so the daemon never has to re-read
    ``config.toml`` at execution time. This is what makes edits to ``config.toml``
    take effect for new submissions without a daemon restart, and it records the
    exact configuration used in the provenance. Falls back to the ambient file
    for callers that do not pass ``config`` (e.g. older submissions).
    """
    if "config" in inputs:
        return ProjectConfig.model_validate(inputs.config.get_dict())
    return get_config()
