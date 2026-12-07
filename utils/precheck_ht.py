#!/usr/bin/env python3
"""Check fetched MC2D JSON files before an HT submission: what will run, sizes, resources, storage.

For every entry in the given ``mc2d_*.json`` files it applies the same filters as
``aiida-gw run`` (elements covered by the configured basis/potential files, even electron count,
optionally non-magnetic) and reports per element count:

- how many structures will run and why the others are skipped,
- that 2D preparation keeps all interatomic distances (layer not torn across the cell),
- the resource class each structure gets on the selected cluster,
- a storage estimate (Hartree cube scales with cell volume; ~7 MB for MoS2 in a 20 Å cell).

Examples (from the repository root):

    python utils/precheck_ht.py structures_pbev1_20261204/mc2d_2elements_*.json --exclude-magnetic
    python utils/precheck_ht.py structures_pbev1_20261204/mc2d_3elements_1.json --cluster rosi --list
"""

from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np

MAGNETIC_STATES = {"ferromagnetic", "antiferromagnetic", "ferrimagnetic"}
CUBE_MB_PER_A3 = 7.20 / (3.184**2 * np.sqrt(3) / 2 * 20.0)  # measured: MoS2, 20 Å cell
OTHER_MB_PER_RUN = 3.4  # aiida.out, band structures, DOS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_files", nargs="+", help="mc2d_*.json files from 'aiida-gw fetch-pbev1'")
    parser.add_argument("--cluster", help="config.toml [clusters.<name>] for the resource classes")
    parser.add_argument("--exclude-magnetic", action="store_true", help="skip FM/AFM entries (as 'aiida-gw run --exclude-magnetic')")
    parser.add_argument("--list", action="store_true", help="also list every structure that will run")
    args = parser.parse_args(argv)

    from pymatgen.core import Element, Structure

    from aiida_gw.codes.cp2k.data_reader import get_supported_elements
    from aiida_gw.core.config import load_config
    from aiida_gw.transformations.structures import layer_thickness, prepare_2d_structure

    cfg = load_config(cluster=args.cluster)
    gw = cfg.gw
    supported = get_supported_elements(
        gw.basis_set_file, None if gw.auto_ri else gw.ri_basis_set_file, gw.potential_file,
        orb_basis=gw.orb_basis, xc_functional=gw.xc_functional or "PBE",
    )
    print(f"cluster {cfg.cluster or '-'} | basis {gw.orb_basis}: {len(supported)} supported elements")

    stats = collections.defaultdict(collections.Counter)
    missing = collections.defaultdict(collections.Counter)
    sizes, storage, runnable = collections.defaultdict(list), collections.defaultdict(float), []
    for path in args.json_files:
        for entry in json.load(open(path)):
            n_el = entry.get("nelements") or len(entry.get("elements", []))
            st = stats[n_el]
            st["fetched"] += 1
            miss = set(entry.get("elements", [])) - supported
            if miss:
                st["skip: unsupported element"] += 1
                missing[n_el].update(miss)
                continue
            if args.exclude_magnetic and entry.get("magnetic_state") in MAGNETIC_STATES:
                st["skip: magnetic"] += 1
                continue
            s = Structure.from_dict(entry["structure"])
            n_elec = sum(Element(el).Z * amt for el, amt in s.composition.get_el_amt_dict().items())
            if int(round(n_elec)) % 2:
                st["skip: odd electrons"] += 1
                continue
            p = prepare_2d_structure(s, vacuum=gw.vacuum, supercell=gw.supercell, min_vacuum_gap=gw.min_vacuum_gap)
            d0 = (s.distance_matrix + np.eye(len(s)) * 1e9).min()
            d1 = (p.distance_matrix + np.eye(len(p)) * 1e9).min()
            if abs(d0 - d1) > 1e-3:
                st["GEOMETRY BROKEN by preparation"] += 1
            st["will run"] += 1
            rc = cfg.resource_class_for(len(p))
            st[f"class {rc.name if rc else '-'}"] += 1
            sizes[n_el].append(len(p))
            storage[n_el] += p.volume * CUBE_MB_PER_A3 + OTHER_MB_PER_RUN
            runnable.append((entry.get("id"), entry.get("formula"), len(p), rc.name if rc else "-",
                             round(layer_thickness(s), 1), round(p.lattice.c, 1), path))

    for n_el in sorted(stats):
        st = stats[n_el]
        print(f"\n=== {n_el}-element: {st['fetched']} fetched, {st['will run']} will run")
        for key in sorted(k for k in st if k not in ("fetched", "will run")):
            print(f"  {key:<32} {st[key]}")
        if sizes[n_el]:
            ns = np.array(sizes[n_el])
            print(f"  atoms per cell: median {int(np.median(ns))}, 90% {int(np.percentile(ns, 90))}, max {ns.max()}")
            print(f"  storage estimate: {storage[n_el] / 1e3:.1f} GB uncompressed (~{storage[n_el] / 1e3 / 5:.1f} GB after "
                  "'verdi storage maintain --full --compress')")
        if missing[n_el]:
            print(f"  unsupported elements: {dict(missing[n_el].most_common())}")
    if args.list:
        print(f"\n{'id':<11} {'formula':<16} {'atoms':>5} {'class':<6} {'thick':>5} {'c':>5}  file")
        for row in runnable:
            print(f"{row[0]:<11} {row[1]:<16} {row[2]:>5} {row[3]:<6} {row[4]:>5} {row[5]:>5}  {row[6]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
