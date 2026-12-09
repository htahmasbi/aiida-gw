from __future__ import annotations

import copy
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml
from aiida.orm import Code, Dict, Int, KpointsData, SinglefileData, StructureData
from aiida.plugins import DataFactory, WorkflowFactory

from aiida_gw.core.config import ProjectConfig

logger = logging.getLogger(__name__)

StructureData = DataFactory("core.structure")
Cp2kBaseWorkChain = WorkflowFactory("cp2k.base")


def get_kpoints(kpoints_distance: float | None, structure: StructureData) -> KpointsData | None:
    """Compute KpointsData from a target k-point distance using the structure cell."""
    if kpoints_distance is None:
        return None
    KpointsData = DataFactory("core.array.kpoints")
    mesh = KpointsData()
    mesh.set_cell_from_structure(structure)
    mesh.set_kpoints_mesh_from_density(distance=kpoints_distance)
    return mesh


def get_cp2k_files_path() -> Path:
    """Return the path to the CP2K files directory."""
    return Path(__file__).parent.parent / "codes" / "cp2k" / "cp2k_files"


def load_protocol(protocol_name: str = "protocol_SIRIUS.yml") -> dict:
    """Load a CP2K protocol YAML file from cp2k_files."""
    path = get_cp2k_files_path() / protocol_name
    if not path.exists():
        raise FileNotFoundError(f"Protocol file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_atom_data(basis_pseudo: str) -> dict:
    """Load atom data YAML/JSON from cp2k_files."""
    path = get_cp2k_files_path() / basis_pseudo
    if not path.exists():
        raise FileNotFoundError(
            f"Atom data file not found: {path} "
            f"(basis_pseudo from protocol). Without it no &KIND sections can be generated."
        )
    with open(path) as f:
        return json.load(f) if basis_pseudo.endswith(".json") else yaml.safe_load(f)


def _is_cp2k_key(key: str) -> bool:
    """Check if *key* is valid in a CP2K input section (uppercase, ``_``, or ``###``-prefixed)."""
    return key.isupper() or key == "_" or key.startswith("###")


def _strip_invalid_keys(d: dict) -> None:
    """Recursively remove keys invalid for the CP2K input generator."""
    for k in list(d.keys()):
        v = d[k]
        if isinstance(v, dict):
            _strip_invalid_keys(v)
        if not _is_cp2k_key(k):
            del d[k]


def dict_merge(base: dict, merge: dict) -> dict:
    """Recursively merge merge into base."""
    for k, v in merge.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            dict_merge(base[k], v)
        else:
            base[k] = v
    return base


def get_kinds_section_qs(
    structure,
    atom_data: dict,
    gw_config=None,
    xc_functional: str | None = None,
) -> dict:
    """Build &KIND section for QUICKSTEP.

    Uses ``basis_set`` + ``pseudopotential`` from *atom_data* for ORB/POTENTIAL.
    RI auxiliary is always resolved from the configured RI basis file when
    *gw_config* is available. When ``resolve_from_files`` is also ``True``, the
    orbital basis and potential are resolved from their configured files too.

    When *xc_functional* is given, only potentials matching that functional
    are considered during auto-resolution.
    """
    kinds = []
    ase = structure.get_ase()
    symbols = ase.get_chemical_symbols()
    seen = set()
    for symbol in symbols:
        if symbol in seen:
            continue
        seen.add(symbol)

        basis_data = atom_data.get("basis_set", {})
        pseudo_data = atom_data.get("pseudopotential", {})

        elem_override = gw_config.element_settings.get(symbol) if gw_config else None
        resolve_from_files = gw_config and gw_config.resolve_from_files

        if elem_override:
            orb = elem_override.orb_basis
            pot = elem_override.potential
            if resolve_from_files and (orb is None or pot is None):
                # Resolve the missing part consistently with the given one (same valence charge)
                pair_orb, pair_pot = _resolve_pair_for_element(
                    symbol, gw_config, xc_functional=xc_functional, orb_basis=orb or gw_config.orb_basis
                )
                orb = orb or pair_orb
                pot = pot or pair_pot
            orb = orb if orb is not None else basis_data.get(symbol)
            pot = pot if pot is not None else pseudo_data.get(symbol)
            ri = elem_override.ri_basis
            if ri is None:
                ri = _resolve_ri_for_element(symbol, gw_config) if resolve_from_files and not gw_config.auto_ri else None
        elif resolve_from_files:
            orb, pot = _resolve_pair_for_element(symbol, gw_config, xc_functional=xc_functional)
            orb = orb or basis_data.get(symbol)
            pot = pot or pseudo_data.get(symbol)
            ri = None if gw_config.auto_ri else _resolve_ri_for_element(symbol, gw_config)
        else:
            orb = basis_data.get(symbol)
            pot = pseudo_data.get(symbol)
            ri = None

        if orb is None:
            logger.warning("No orbital basis found for %s in atom_data, using 'DEFAULT'", symbol)
            orb = "DEFAULT"
        if pot is None:
            logger.warning("No potential found for %s in atom_data, using 'DEFAULT'", symbol)
            pot = "DEFAULT"

        kind: dict[str, str] = {
            "_": symbol,
            "BASIS_SET ORB": orb,
            "POTENTIAL": pot,
        }
        # With AUTO_RI, CP2K builds the RI basis itself; an RI_AUX kind would be ignored at
        # best, so it is never written.
        if ri and not (gw_config is not None and gw_config.auto_ri):
            kind["BASIS_SET RI_AUX"] = ri
        kinds.append(kind)
    return {"FORCE_EVAL": {"SUBSYS": {"KIND": kinds}}}


def _resolve_ri_for_element(symbol: str, gw_config) -> str | None:
    """Auto-resolve RI basis for *symbol* from the configured RI basis file."""
    try:
        from aiida_gw.codes.cp2k.data_reader import resolve_ri_basis_name

        return resolve_ri_basis_name(
            gw_config.ri_basis_set_file,
            symbol,
            accuracy_target=gw_config.ri_basis_accuracy_target,
            orb_basis=gw_config.orb_basis,
        )
    except Exception as exc:
        logger.error(f"Could not auto-resolve RI basis for {symbol}: {exc}")
        print(f"Error: Could not auto-resolve RI basis for {symbol}: {exc}", file=sys.stderr)
        return None


def _resolve_pair_for_element(
    symbol: str, gw_config, xc_functional: str | None = None, orb_basis: str | None = None
) -> tuple[str | None, str | None]:
    """Orbital basis and potential for *symbol* with matching valence charge (see resolve_basis_and_potential)."""
    try:
        from aiida_gw.codes.cp2k.data_reader import resolve_basis_and_potential

        return resolve_basis_and_potential(
            gw_config.basis_set_file,
            gw_config.potential_file,
            symbol,
            orb_basis=orb_basis or gw_config.orb_basis,
            xc_functional=xc_functional,
        )
    except Exception as exc:
        logger.error(f"Could not auto-resolve basis/potential for {symbol}: {exc}")
        print(f"Error: Could not auto-resolve basis/potential for {symbol}: {exc}", file=sys.stderr)
        return None, None


def _resolve_orbital_for_element(symbol: str, gw_config) -> str | None:
    """Auto-resolve orbital basis name for *symbol* from the configured basis file."""
    try:
        from aiida_gw.codes.cp2k.data_reader import resolve_orbital_basis_name

        return resolve_orbital_basis_name(
            gw_config.basis_set_file,
            symbol,
            orb_basis=gw_config.orb_basis,
        )
    except Exception as exc:
        logger.error(f"Could not auto-resolve orbital basis for {symbol}: {exc}")
        print(f"Error: Could not auto-resolve orbital basis for {symbol}: {exc}", file=sys.stderr)
        return None


def _resolve_potential_for_element(symbol: str, gw_config, xc_functional: str | None = None) -> str | None:
    """Auto-resolve potential name for *symbol* from the configured potential file.

    When *xc_functional* is given (e.g. ``"PBE"``), only potentials matching
    that functional are considered.
    """
    try:
        from aiida_gw.codes.cp2k.data_reader import resolve_potential_name

        return resolve_potential_name(gw_config.potential_file, symbol, xc_functional=xc_functional)
    except Exception as exc:
        logger.error(f"Could not auto-resolve potential for {symbol}: {exc}")
        print(f"Error: Could not auto-resolve potential for {symbol}: {exc}", file=sys.stderr)
        return None


def get_kinds_section_sirius(structure, atom_data: dict) -> dict:
    """Build &KIND section for SIRIUS with UPF potentials."""
    kinds = []
    ase = structure.get_ase()
    symbols = ase.get_chemical_symbols()
    seen = set()
    for symbol in symbols:
        if symbol in seen:
            continue
        seen.add(symbol)
        entry = atom_data.get(symbol)
        if entry is None:
            logger.warning("No SIRIUS potential data found for %s, skipping KIND section", symbol)
            continue
        upf_stem = Path(entry["filename"]).stem
        kind = {
            "_": symbol,
            "POTENTIAL": f"UPF {upf_stem}.json",
        }
        kinds.append(kind)
    return {"FORCE_EVAL": {"SUBSYS": {"KIND": kinds}}}


def get_cube_print_section(cube_files: list[str] | None = None) -> dict:
    """Build a DFT.PRINT section that writes cube files.

    Args:
        cube_files: List of CP2K PRINT section names (e.g. ``V_HARTREE_CUBE``,
            ``E_DENSITY_CUBE``). If None, returns both (backward-compatible default).

    Returns a dict to be merged under ``FORCE_EVAL/DFT/PRINT``.
    """
    all_cubes = {
        "V_HARTREE_CUBE": {"_": "ON", "STRIDE": "1 1 1"},
        "E_DENSITY_CUBE": {"_": "ON", "STRIDE": "1 1 1"},
    }
    if cube_files is None:
        enabled = all_cubes
    else:
        enabled = {k: v for k, v in all_cubes.items() if k in cube_files}
    if not enabled:
        return {}
    return {"PRINT": enabled}


def get_file_section_qs() -> dict:
    """Get CP2K file resources for QUICKSTEP (GTH potentials + basis sets)."""
    cp2k_files = get_cp2k_files_path()
    files = {}
    for fname in ["GTH_POTENTIALS", "GTH_BASIS_SETS", "BASIS_MOLOPT", "BASIS_MOLOPT_UCL"]:
        path = cp2k_files / fname
        if path.exists():
            with open(path, "rb") as fh:
                files[fname] = SinglefileData(file=fh)
    if not files:
        logger.warning("No standard CP2K data files found in %s. The calculation may fail.", cp2k_files)
    return files


def basis_set_files(gw_cfg) -> list[str]:
    """Configured basis set files CP2K needs: the RI file is only needed without AUTO_RI."""
    files = [gw_cfg.basis_set_file]
    if not gw_cfg.auto_ri:
        files.append(gw_cfg.ri_basis_set_file)
    return [f for f in files if f]


def get_config_file_section(gw_cfg) -> dict:
    """Get CP2K ``file`` inputs for the basis/potential files configured in the project.

    Each configured file readable on the submitting host is attached as a
    :class:`SinglefileData`, which aiida-cp2k ships into the calculation directory
    through ``local_copy_list``. CP2K then resolves the bare names written into
    ``BASIS_SET_FILE_NAME``/``POTENTIAL_FILE_NAME`` there, so the input never depends
    on the cluster filesystem layout.

    A configured path that cannot be read locally is not shipped: the caller keeps the
    value as configured and CP2K reads it on the cluster directly.
    """
    configured = [*basis_set_files(gw_cfg), *([gw_cfg.potential_file] if gw_cfg.potential_file else [])]
    if not configured:
        return get_file_section_qs()

    files = {}
    for path in configured:
        fpath = Path(path)
        if not fpath.is_file():
            logger.warning(
                "Configured CP2K data file %s is not readable on this host; keeping '%s' in the "
                "input, which must then be readable by CP2K itself.",
                path,
                path,
            )
            continue
        if fpath.name in files:
            logger.warning(
                "%s shares its file name with another configured file; only one of them is shipped.",
                path,
            )
            continue
        files[fpath.name] = SinglefileData(file=fpath)
    return files


def shipped_file_name(path: str, shipped: dict) -> str:
    """Return the value to write for *path* in the CP2K input.

    Bare file name when the file is shipped to the calculation directory, otherwise the
    value as configured (an absolute cluster path CP2K can read directly).
    """
    name = Path(path).name
    return name if name in shipped else path


def _force_periodic_mesh(kp_obj: KpointsData, periodic: str) -> None:
    """Force k-point mesh to 1 in non-periodic directions (vacuum)."""
    kmesh = list(kp_obj.get_kpoints_mesh()[0])
    changed = False
    if "X" not in periodic and kmesh[0] != 1:
        kmesh[0] = 1
        changed = True
    if "Y" not in periodic and kmesh[1] != 1:
        kmesh[1] = 1
        changed = True
    if "Z" not in periodic and kmesh[2] != 1:
        kmesh[2] = 1
        changed = True
    if changed:
        kp_obj.set_kpoints_mesh(kmesh)


def _scf_mesh(params: dict) -> list[int] | None:
    """Return the Monkhorst-Pack mesh written to FORCE_EVAL/DFT/KPOINTS/SCHEME, if any."""
    scheme = params.get("FORCE_EVAL", {}).get("DFT", {}).get("KPOINTS", {}).get("SCHEME", "")
    tokens = str(scheme).split()
    if len(tokens) == 4 and tokens[0].upper() == "MONKHORST-PACK":
        return [int(t) for t in tokens[1:]]
    return None


def get_cutoff_sirius(atom_data: dict, structure, relax_factor: float | None = None) -> tuple[int, int]:
    """Compute PW_CUTOFF and GK_CUTOFF from SIRIUS pseudopotential data.

    Args:
        atom_data: Dict with element keys containing cutoff_wfc and cutoff_rho.
        structure: StructureData to extract element symbols.
        relax_factor: Optional scale factor for relaxation runs (e.g. 0.8).

    Returns:
        (pw_cutoff, gk_cutoff)
    """
    gk = [6]
    pw = [12]
    ase = structure.get_ase()
    for symbol in set(ase.get_chemical_symbols()):
        if symbol in atom_data:
            gk.append(round(0.5 + atom_data[symbol]["cutoff_wfc"] ** 0.5))
            pw.append(round(atom_data[symbol]["cutoff_rho"] ** 0.5))
            pw.append(2 * max(gk))
    pw_cutoff = max(pw)
    gk_cutoff = max(gk)
    if relax_factor is not None:
        pw_cutoff = round(pw_cutoff * relax_factor)
        gk_cutoff = round(gk_cutoff * relax_factor)
        if pw_cutoff < 2 * gk_cutoff:
            pw_cutoff = 2 * gk_cutoff
    return pw_cutoff, gk_cutoff


def get_file_section_sirius(structure, atom_data: dict) -> dict:
    """Get pseudopotential files for SIRIUS."""
    cp2k_files = get_cp2k_files_path() / "pseudopotentials"
    files = {}
    ase = structure.get_ase()
    symbols = ase.get_chemical_symbols()
    seen = set()
    for symbol in symbols:
        if symbol in seen:
            continue
        seen.add(symbol)
        fname = atom_data[symbol]["filename"]
        path = cp2k_files / f"{Path(fname).stem}.json"
        if path.exists():
            with open(path, "rb") as fh:
                files[symbol] = SinglefileData(file=fh)
    return files


_INPLANE_PATHS: dict[str, list[tuple[str, float, float, float]]] = {
    "hexagonal": [
        ("GAMMA", 0.0, 0.0, 0.0),
        ("M", 0.5, 0.0, 0.0),
        ("K", 1 / 3, 1 / 3, 0.0),
        ("GAMMA", 0.0, 0.0, 0.0),
    ],
    "square": [
        ("GAMMA", 0.0, 0.0, 0.0),
        ("X", 0.5, 0.0, 0.0),
        ("M", 0.5, 0.5, 0.0),
        ("GAMMA", 0.0, 0.0, 0.0),
    ],
    "rectangular": [
        ("GAMMA", 0.0, 0.0, 0.0),
        ("X", 0.5, 0.0, 0.0),
        ("S", 0.5, 0.5, 0.0),
        ("Y", 0.0, 0.5, 0.0),
        ("GAMMA", 0.0, 0.0, 0.0),
    ],
    "oblique": [
        ("GAMMA", 0.0, 0.0, 0.0),
        ("X", 0.5, 0.0, 0.0),
        ("M", 0.5, 0.5, 0.0),
        ("Y", 0.0, 0.5, 0.0),
        ("GAMMA", 0.0, 0.0, 0.0),
    ],
}


def _classify_2d_lattice(structure) -> str:
    """Classify 2D Bravais lattice from a prepared structure.

    Assumes XY orientation (Z = vacuum): cell[0] (A) and cell[1] (B) are the
    in-plane vectors.
    """
    import numpy as np

    matrix = np.array(structure.cell)
    return _classify_from_vectors(matrix[0], matrix[1])


def _inplane_angle(structure) -> float:
    """Angle (degrees) between the in-plane vectors A and B of a prepared XY structure."""
    import math

    import numpy as np

    a_vec, b_vec = np.array(structure.cell)[:2]
    cos_gamma = float(np.dot(a_vec, b_vec) / (np.linalg.norm(a_vec) * np.linalg.norm(b_vec)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_gamma))))


def _classify_from_vectors(a_vec, b_vec) -> str:
    """Angle/ratio heuristic for 2D Bravais lattice classification."""
    import math

    import numpy as np

    a_len = float(np.linalg.norm(a_vec))
    b_len = float(np.linalg.norm(b_vec))
    cos_gamma = np.dot(a_vec, b_vec) / (a_len * b_len)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = math.degrees(math.acos(cos_gamma))
    ratio = min(a_len, b_len) / max(a_len, b_len)
    angle_tol = 15.0
    ratio_tol = 0.15

    if (abs(gamma - 120) < angle_tol or abs(gamma - 60) < angle_tol) and (1.0 - ratio) < ratio_tol:
        return "hexagonal"
    if abs(gamma - 90) < angle_tol and (1.0 - ratio) < ratio_tol:
        return "square"
    if abs(gamma - 90) < angle_tol:
        return "rectangular"
    return "oblique"


def classify_from_spacegroup(pmg_structure) -> str:
    """Classify 2D Bravais lattice using pymatgen's SpacegroupAnalyzer.

    Analyzes the *original* 3D structure (before vacuum/supercell) to determine
    the crystal system and maps it to one of our path types.
    """
    import numpy as np

    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        analyzer = SpacegroupAnalyzer(pmg_structure, symprec=0.05)
        crystal_system = analyzer.get_crystal_system()
    except Exception:
        return _classify_from_vectors(
            np.array(pmg_structure.lattice.matrix[0]),
            np.array(pmg_structure.lattice.matrix[1]),
        )

    mapping = {
        "hexagonal": "hexagonal",
        "trigonal": "hexagonal",
        "tetragonal": "square",
        "orthorhombic": "rectangular",
        "monoclinic": "oblique",
        "triclinic": "oblique",
    }
    return mapping.get(crystal_system, "oblique")


def get_bandstructure_path(structure, original_pmg_structure=None) -> list[str]:
    """Generate CP2K SPECIAL_POINT lines from the 2D in-plane Bravais lattice.

    Uses *original_pmg_structure* when available (SpacegroupAnalyzer),
    otherwise falls back to the angle/ratio heuristic on *structure*.
    """
    if original_pmg_structure is not None:
        lattice = classify_from_spacegroup(original_pmg_structure)
    else:
        lattice = _classify_2d_lattice(structure)
    path = _INPLANE_PATHS.get(lattice, _INPLANE_PATHS["oblique"])
    if lattice == "hexagonal" and _inplane_angle(structure) < 90.0:
        # (1/3, 1/3) is K only for a 120 deg cell; for a 60 deg cell K is (1/3, 2/3).
        path = [("K", 1 / 3, 2 / 3, 0.0) if p[0] == "K" else p for p in path]
    # Coordinates in units of the reciprocal vectors (UNITS B_VECTOR); b3 is the vacuum direction.
    return [
        f"{label}  {k0:f}  {k1:f}  {k2:f}"
        for label, k0, k1, k2 in path
    ]


class Cp2kBuilder:
    """Build inputs for CP2K workchains using protocol files."""

    def __init__(self, config: ProjectConfig):
        self.config = config

    def build_scf_inputs(
        self,
        structure: StructureData,
        code: Code,
        protocol_section: str = "scf",
        protocol_name: str = "protocol_SIRIUS.yml",
        kpoints_mesh: list[int] | None = None,
        kpoints_distance: float | None = None,
        metadata_options: dict | None = None,
    ) -> dict:
        """Build inputs for a CP2K calculation (SCF or other)."""
        protocol = load_protocol(protocol_name)
        if protocol_section not in protocol:
            raise KeyError(f"Section '{protocol_section}' not found in {protocol_name}")

        # --- Pre-flight element coverage check ---
        if self.config.gw.resolve_from_files:
            try:
                from aiida_gw.codes.cp2k.data_reader import get_supported_elements

                supported = get_supported_elements(
                    self.config.gw.basis_set_file,
                    None if self.config.gw.auto_ri else self.config.gw.ri_basis_set_file,
                    self.config.gw.potential_file,
                    orb_basis=self.config.gw.orb_basis,
                    accuracy_target=self.config.gw.ri_basis_accuracy_target,
                    xc_functional=self.config.gw.xc_functional,
                )
                ase = structure.get_ase()
                missing = set(ase.get_chemical_symbols()) - supported
                if missing:
                    raise ValueError(
                        f"Elements {missing} not supported by configured "
                        f"basis/potential/RI files. Supported: {supported}"
                    )
            except ValueError:
                raise
            except Exception as exc:
                logger.warning("Could not validate element coverage: %s", exc)

        params = copy.deepcopy(protocol[protocol_section])
        basis_pseudo = protocol.get("basis_pseudo", "")

        atom_data = load_atom_data(basis_pseudo)
        method = (
            params.get("FORCE_EVAL", {})
            .get("METHOD", "SIRIUS")
        )

        # Ensure GLOBAL exists
        params.setdefault("GLOBAL", {})
        if "RUN_TYPE" not in params["GLOBAL"]:
            params["GLOBAL"]["RUN_TYPE"] = "ENERGY_FORCE"

        params["### JOB_TYPE"] = protocol_section

        # Set up builder
        builder = Cp2kBaseWorkChain.get_builder()
        builder.cp2k.structure = structure

        # Effective cell periodicity: config always wins (set on &CELL below),
        # so the k-mesh must be forced consistently with it, not with the protocol value.
        periodic = self.config.gw.cell_periodic

        # K-points priority: CLI kpoints_mesh > explicit kpoints_distance > protocol kpoints_distance
        kp_obj = None
        if kpoints_mesh and kpoints_mesh != [1, 1, 1]:
            kp_obj = KpointsData()
            kp_obj.set_kpoints_mesh(kpoints_mesh)
        else:
            if kpoints_distance is None:
                kpoints_distance = params.pop("kpoints_distance", None)
            else:
                params.pop("kpoints_distance", None)
            kp_obj = get_kpoints(kpoints_distance, structure)
        if kp_obj is not None:
            # Force non-periodic directions to mesh=1 (vacuum direction)
            _force_periodic_mesh(kp_obj, periodic)
            mesh, _ = kp_obj.get_kpoints_mesh()
            # Inject KPOINTS section directly into params instead of using
            # builder.cp2k.kpoints, because the plugin's prepare_for_submission
            # overrides the entire KPOINTS section (stripping extra keywords).
            kp_sec = params.setdefault("FORCE_EVAL", {}).setdefault("DFT", {}).setdefault("KPOINTS", {})
            kp_sec["SCHEME"] = f"MONKHORST-PACK {mesh[0]} {mesh[1]} {mesh[2]}"
            kp_sec.setdefault("EPS_GEO", "1.0E-8")
            kp_sec.setdefault("FULL_GRID", "OFF")
            kp_sec.setdefault("SYMMETRY", "OFF")
            kp_sec.setdefault("PARALLEL_GROUP_SIZE", -1)
        else:
            mesh = None

        # --- Method-specific handling ---
        if "SIRIUS" in method.upper():
            # SIRIUS path
            params.setdefault("FORCE_EVAL", {})
            dft = params["FORCE_EVAL"].setdefault("DFT", {})
            dft.setdefault("XC", {}).setdefault("XC_FUNCTIONAL", {"_": "PBE"})

            if atom_data:
                dict_merge(params, get_kinds_section_sirius(structure, atom_data))
                builder.cp2k.file = get_file_section_sirius(structure, atom_data)

                if "PW_DFT" in params.get("FORCE_EVAL", {}):
                    pw_dft = params["FORCE_EVAL"]["PW_DFT"]
                    pw_params = pw_dft.setdefault("PARAMETERS", {})
                    pw_control = pw_dft.setdefault("CONTROL", {})
                    pw_control["MPI_GRID_DIMS"] = f"1 {self.config.metadata_options.num_mpiprocs_per_machine}"
                    if mesh and mesh != (1, 1, 1):
                        pw_params["NGRIDK"] = f"{mesh[0]} {mesh[1]} {mesh[2]}"

                    pw_cutoff, gk_cutoff = get_cutoff_sirius(atom_data, structure)
                    pw_params["PW_CUTOFF"] = pw_cutoff
                    pw_params["GK_CUTOFF"] = gk_cutoff

        else:
            # QS/GPW path — used for GW and standard Quickstep calculations
            params["FORCE_EVAL"]["METHOD"] = "Quickstep"

            # Load basis/potential filenames and MGRID from config
            gw_cfg = self.config.gw
            shipped = get_config_file_section(gw_cfg)
            dft = params["FORCE_EVAL"].setdefault("DFT", {})
            dft.setdefault("BASIS_SET_FILE_NAME", [])
            dft.setdefault("POTENTIAL_FILE_NAME", "")
            dft.setdefault("MGRID", {})

            # Set basis set file names. Files shipped to the calculation directory are
            # referenced by their bare name; anything else keeps the configured path.
            file_list = dft["BASIS_SET_FILE_NAME"]
            if not isinstance(file_list, list):
                file_list = [file_list]
            for cfg_path in basis_set_files(gw_cfg):
                name = shipped_file_name(cfg_path, shipped)
                if name not in file_list:
                    file_list.append(name)
            dft["BASIS_SET_FILE_NAME"] = file_list

            if gw_cfg.potential_file:
                dft["POTENTIAL_FILE_NAME"] = shipped_file_name(gw_cfg.potential_file, shipped)

            # Set MGRID cutoff from config
            dft["MGRID"]["CUTOFF"] = self.config.gw.cutoff
            dft["MGRID"]["REL_CUTOFF"] = self.config.gw.rel_cutoff

            # Set QS defaults from config — only when explicitly configured;
            # otherwise the protocol YAML value stands.
            qs = dft.setdefault("QS", {})
            qs["METHOD"] = self.config.gw.qs_method
            if self.config.gw.eps_default is not None:
                qs["EPS_DEFAULT"] = self.config.gw.eps_default
            if self.config.gw.eps_pgf_orb is not None:
                qs["EPS_PGF_ORB"] = self.config.gw.eps_pgf_orb

            # SCF section — same opt-in override semantics
            scf = dft.setdefault("SCF", {})
            if self.config.gw.eps_scf is not None:
                scf["EPS_SCF"] = self.config.gw.eps_scf
            if self.config.gw.max_scf is not None:
                scf["MAX_SCF"] = self.config.gw.max_scf
            mixing_overrides = {
                "ALPHA": self.config.gw.mixing_alpha,
                "BETA": self.config.gw.mixing_beta,
                "NBROYDEN": self.config.gw.mixing_nbroyden,
            }
            mixing_overrides = {k: v for k, v in mixing_overrides.items() if v is not None}
            if mixing_overrides:
                mixing = scf.setdefault("MIXING", {})
                mixing["METHOD"] = "BROYDEN_MIXING"
                mixing.update(mixing_overrides)

            # POISSON section — config wins over protocol
            poisson = dft.setdefault("POISSON", {})
            poisson["PERIODIC"] = self.config.gw.periodic
            poisson["POISSON_SOLVER"] = self.config.gw.poisson_solver

            cube_files = self.config.gw.cube_files
            if cube_files:
                dict_merge(dft, get_cube_print_section(cube_files))

            # Determine XC functional — config override wins, fall back to protocol
            xc_functional = self.config.gw.xc_functional
            if xc_functional is None:
                xc_functional = (
                    params.get("FORCE_EVAL", {})
                    .get("DFT", {})
                    .get("XC", {})
                    .get("XC_FUNCTIONAL", {})
                    .get("_")
                )

            # Generate KIND sections from atom_data (includes RI_AUX if available)
            if atom_data:
                dict_merge(params, get_kinds_section_qs(structure, atom_data, gw_config=self.config.gw, xc_functional=xc_functional))
                if shipped:
                    builder.cp2k.file = shipped

        # --- Set cell vectors from structure ---
        fe = params.get("FORCE_EVAL", {})
        cell = fe.get("SUBSYS", {}).get("CELL", {})
        for i, key in enumerate(["A", "B", "C"]):
            cell[key] = (
                f'{structure.cell[i][0]:<15} '
                f'{structure.cell[i][1]:<15} {structure.cell[i][2]:<15}'
            )

        # Cell periodicity — config wins over protocol
        cell["PERIODIC"] = self.config.gw.cell_periodic

        # Strip any keys invalid for the CP2K input generator
        _strip_invalid_keys(params)

        # Build the final parameters dict
        builder.cp2k.parameters = Dict(dict=params)
        builder.cp2k.code = code

        retrieve_list = [
            "aiida.inp", "aiida-pos-1.xyz", "aiida-frc-1.xyz",
            "aiida-1.cell", "aiida-s_p_forces-1_0.xyz",
            "aiida-s_p_stress_tensor-1_0.stress_tensor",
            "aiida-1.stress", "aiida.coords.xyz",
            "aiida-1.restart",
            # Full CP2K output for debugging/archival
            "aiida.out",
            # GW bandstructure outputs from CP2K BANDSTRUCTURE section
            "aiida-BANDSTRUCTURE*",
            # DOS/PDOS outputs from CP2K PRINT/DOS section
            "aiida-dos.dat",
            "aiida-pdos*",
            # Custom-named GW outputs (alternative to aiida-* naming)
            "bandstructure_SCF_and_G0W0",
            "bandstructure_SCF_and_G0W0_plus_SOC",
            "bandstructure_DFT",
            "bandstructure_DFT_plus_SOC",
            "DOS_PDOS_SCF.out",
            "DOS_PDOS_G0W0.out",
            "DOS_PDOS_SCF_SOC.out",
            "DOS_PDOS_G0W0_SOC.out",
        ]
        if self.config.gw.retrieve_wfn_restart:
            # Binary k-point wavefunction restarts: ~60 MB each for a 3-atom TMD cell, growing
            # with system size. They stay in the remote work directory either way.
            retrieve_list += ["aiida-RESTART.kp", "aiida-RESTART.kp.bak-1"]
        if self.config.gw.cube_files:
            retrieve_list.append(("aiida-*.cube", ".", 1))
        builder.cp2k.settings = Dict(dict={"additional_retrieve_list": retrieve_list})

        if metadata_options:
            builder.cp2k.metadata.options = metadata_options
        else:
            # Size-dependent resources (config resource_classes), e.g. exclusive nodes for large cells
            md = self.config.metadata_for(len(structure.sites))
            builder.cp2k.metadata.options = md.to_dict()
            rc = self.config.resource_class_for(len(structure.sites))
            if rc is not None:
                builder.cp2k.metadata.description = f"resource class {rc.name} ({len(structure.sites)} atoms)"

        parser_name = (
            "cp2k_simple_parser"
            if "CELL_OPT" in str(params.get("GLOBAL", {}).get("RUN_TYPE", ""))
            else "cp2k_efs_parser"
        )
        builder.cp2k.metadata.options["parser_name"] = parser_name
        builder.cp2k.metadata.label = protocol_section

        builder.handler_overrides = Dict(dict={"restart_incomplete_calculation": {"enabled": False}})
        builder.max_iterations = Int(1)

        return builder

    def build_gw_inputs(
        self,
        structure: StructureData,
        code: Code,
        protocol_name: str = "protocol_GW.yml",
        kpoints_mesh: list[int] | None = None,
        kpoints_w_mesh: list[int] | None = None,
        kpoints_distance: float | None = None,
        kpoints_w_distance: float | None = None,
        metadata_options: dict | None = None,
        bandstructure_path: list[str] | None = None,
    ) -> dict:
        """Build inputs for a CP2K GW calculation.

        Args:
            bandstructure_path: Pre-computed SPECIAL_POINT lines from the
                *original* structure (before vacuum/supercell). When given,
                this is used instead of auto-detecting from *structure*.
        """
        gw_config = self.config.gw

        builder = self.build_scf_inputs(
            structure=structure,
            code=code,
            protocol_section="gw",
            protocol_name=protocol_name,
            kpoints_mesh=kpoints_mesh,
            kpoints_distance=kpoints_distance,
            metadata_options=metadata_options,
        )

        # Add GW-specific KPOINTS_W and bandstructure path
        # Priority: CLI kpoints_w_mesh > config kpoints_w_distance > protocol kpoints_w_distance
        params = builder.cp2k.parameters.get_dict()

        periodic = self.config.gw.cell_periodic

        # KPOINTS_W priority: explicit mesh > kpoints_w_distance (arg/config/protocol) >
        # config kpoints_w_mesh > the DFT k-mesh actually used (as in the benchmark inputs).
        if kpoints_w_distance is None:
            kpoints_w_distance = params.pop("kpoints_w_distance", None)
        else:
            params.pop("kpoints_w_distance", None)
        if kpoints_w_mesh is not None:
            kpoints_w = list(kpoints_w_mesh)
        elif kpoints_w_distance is not None:
            kw_kp = get_kpoints(kpoints_w_distance, structure)
            _force_periodic_mesh(kw_kp, periodic)
            kpoints_w = list(kw_kp.get_kpoints_mesh()[0])
        elif gw_config.kpoints_w_mesh is not None:
            kpoints_w = list(gw_config.kpoints_w_mesh)
        else:
            kpoints_w = _scf_mesh(params)

        # Non-positive values mean "skip KPOINTS_W" (let CP2K use its default)
        if kpoints_w is not None and any(k <= 0 for k in kpoints_w):
            kpoints_w = None

        bs_sec = params.setdefault("FORCE_EVAL", {}).setdefault("PROPERTIES", {}).setdefault("BANDSTRUCTURE", {})
        gw_sec = bs_sec.setdefault("GW", {})
        if kpoints_w is not None:
            gw_sec["KPOINTS_W"] = " ".join(str(k) for k in kpoints_w)

        if gw_config.dos:
            bs_sec.setdefault("DOS", {})
        else:
            bs_sec.pop("DOS", None)
        if gw_config.soc:
            bs_sec.setdefault("SOC", {})
        else:
            bs_sec.pop("SOC", None)

        # Bandstructure path (pre-computed from the original structure, or auto-detected)
        bs_path = bs_sec.setdefault("BANDSTRUCTURE_PATH", {})
        bs_path["NPOINTS"] = gw_config.bs_npoints
        bs_path["UNITS"] = "B_VECTOR"
        bs_path["SPECIAL_POINT"] = (
            bandstructure_path if bandstructure_path is not None else get_bandstructure_path(structure)
        )

        # GW numerical parameters: config wins over protocol; None = keyword not written
        # (CP2K default applies, and any protocol value is removed so config.toml is authoritative).
        optional = {
            "NUM_TIME_FREQ_POINTS": gw_config.num_time_freq,
            "MEMORY_PER_PROC": gw_config.memory_per_proc,
            "EPS_FILTER": gw_config.eps_filter,
            "REGULARIZATION_RI": gw_config.regularization_ri,
            "CUTOFF_RADIUS_RI": gw_config.cutoff_radius_ri,
        }
        for key, value in optional.items():
            if value is None:
                gw_sec.pop(key, None)
            else:
                gw_sec[key] = value

        # RI-RS + AUTO_RI + grid optimization (CP2K >= 2026.2 periodic GW)
        if gw_config.ri_rs:
            ri_rs = gw_sec.setdefault("RI_RS", {})
            if gw_config.rs_ao_ratio is not None:
                ri_rs.setdefault("GRID_OPTIMIZATION", {})["RS_AO_RATIO"] = gw_config.rs_ao_ratio
            else:
                ri_rs.pop("GRID_OPTIMIZATION", None)
            if gw_config.ri_ao_ratio is not None:
                gw_sec.setdefault("AUTO_RI", {})["RI_AO_RATIO"] = gw_config.ri_ao_ratio
            else:
                gw_sec.pop("AUTO_RI", None)
        else:
            gw_sec.pop("RI_RS", None)
            gw_sec.pop("AUTO_RI", None)

        if gw_config.gw_extra:
            dict_merge(gw_sec, copy.deepcopy(gw_config.gw_extra))
        if gw_config.input_overrides:
            dict_merge(params, copy.deepcopy(gw_config.input_overrides))

        _strip_invalid_keys(params)
        builder.cp2k.parameters = Dict(dict=params)
        return builder
