#!/usr/bin/env python3
"""Show the SLURM header and launch line aiida-gw would generate, without submitting anything.

Builds the GW inputs exactly as ``aiida-gw run`` does (config.toml, cluster section, resource
class by size) and runs an AiiDA dry run: nothing is stored in the profile or sent to a cluster.
Useful to check resources/binding after changing config.toml or the AiiDA computer setup.

Examples (from the repository root, in the aiida environment):

    python utils/dryrun_submit.py structures_pbev1_20261204/mc2d_2elements_1.json --ids mc2d-90 mc2d-768
    python utils/dryrun_submit.py pilot.json --cluster rosi --full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _common import load_profile_from_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_file", help="mc2d_*.json file from 'aiida-gw fetch-pbev1'")
    parser.add_argument("--ids", nargs="+", help="MC2D ids to show (default: first 3 entries)")
    parser.add_argument("--cluster", help="config.toml [clusters.<name>] (default: default_cluster)")
    parser.add_argument("--full", action="store_true", help="print the full job script and CP2K input")
    args = parser.parse_args(argv)

    config = load_profile_from_config(args.cluster)
    from aiida.engine import run_get_node
    from aiida.orm import StructureData, load_code
    from aiida.plugins import CalculationFactory
    from pymatgen.core import Structure

    from aiida_gw.core.builders import Cp2kBuilder, get_bandstructure_path
    from aiida_gw.transformations.structures import prepare_2d_structure

    entries = json.load(open(args.json_file))
    if args.ids:
        by_id = {e.get("id"): e for e in entries}
        entries = [by_id[i] for i in args.ids if i in by_id]
    else:
        entries = entries[:3]

    gw = config.gw
    code = load_code(config.code_label)
    for entry in entries:
        original = Structure.from_dict(entry["structure"])
        prepared = prepare_2d_structure(original, vacuum=gw.vacuum, supercell=gw.supercell, min_vacuum_gap=gw.min_vacuum_gap)
        node = StructureData(pymatgen=prepared)
        builder = Cp2kBuilder(config).build_gw_inputs(
            structure=node, code=code, kpoints_distance=gw.kpoints_distance, kpoints_w_mesh=gw.kpoints_w_mesh,
            bandstructure_path=get_bandstructure_path(node, original_pmg_structure=original),
        )
        inputs = {k: v for k, v in builder.cp2k.items()
                  if k != "metadata" and not (hasattr(v, "keys") and len(list(v.keys())) == 0)}
        meta = dict(builder.cp2k.metadata)
        meta["options"] = dict(meta["options"])
        meta.update(dry_run=True, store_provenance=False)
        _, calc = run_get_node(CalculationFactory("cp2k"), **inputs, metadata=meta)
        folder = Path(calc.dry_run_info["folder"])
        script = (folder / "_aiidasubmit.sh").read_text().splitlines()
        print(f"===== {config.cluster or '-'} | {entry.get('id')} {entry.get('formula')} ({len(prepared)} atoms) | "
              f"{meta.get('description', '')}")
        if args.full:
            print("\n".join(script))
            print("----- aiida.inp")
            print((folder / "aiida.inp").read_text())
        else:
            print("\n".join(line for line in script if line.startswith("#SBATCH") or "cp2k.psmp" in line))
        print(f"(dry-run folder: {folder})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
