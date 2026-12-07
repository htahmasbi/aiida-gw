#!/usr/bin/env python3
"""Per-run report of GwWorkChains: outcome, failure reason, SLURM accounting and gaps.

One line per workflow with its size, resource class, state, failure reason (see
``_common.classify``), SLURM state/elapsed/peak memory per task, and for successful runs the
PBE (MC2D), SCF, G0W0 and G0W0+SOC gaps plus the analytic-continuation reliability of the G0W0
band edges. Use it to babysit HT batches and to size resources.

Examples (from the repository root, in the aiida environment):

    python utils/run_report.py --group gw2026_pilot
    python utils/run_report.py --group gw2026_2el_1 gw2026_2el_2 --failed-only
    python utils/run_report.py --pks 448 453 --csv report.csv
"""

from __future__ import annotations

import argparse
import csv
import sys

from _common import classify, last_calcjob, load_profile_from_config, sacct_info

COLUMNS = [
    "pk", "formula", "nsites", "mc2d_id", "class", "computer", "reason", "slurm_state", "elapsed",
    "maxrss_gb", "pbe_gap", "scf_gap", "g0w0_gap", "g0w0_gap_direct", "g0w0_soc_gap", "edges_reliable",
]


def row_for(wc) -> dict:
    s = wc.inputs.structure
    calc = last_calcjob(wc)
    acct = sacct_info(calc)
    params = wc.outputs.output_parameters.get_dict() if "output_parameters" in wc.outputs else {}
    edges = params.get("g0w0_band_edges") or {}
    description = (calc.description or "") if calc else ""
    return {
        "pk": wc.pk,
        "formula": s.get_formula(),
        "nsites": len(s.sites),
        "mc2d_id": s.base.extras.get("mc2d_id", ""),
        "class": description.split("resource class ")[-1].split(" ")[0] if "resource class" in description else "",
        "computer": calc.computer.label if calc and calc.computer else "",
        "reason": classify(wc),
        "slurm_state": acct.get("State", ""),
        "elapsed": acct.get("Elapsed", ""),
        "maxrss_gb": acct.get("MaxRSS_GB"),
        "pbe_gap": s.base.extras.get("band_gap", None),
        "scf_gap": params.get("scf_gap_indirect"),
        "g0w0_gap": params.get("g0w0_gap_indirect"),
        "g0w0_gap_direct": params.get("g0w0_gap_direct"),
        "g0w0_soc_gap": params.get("g0w0_soc_gap_indirect"),
        "edges_reliable": edges.get("edges_reliable"),
    }


def fmt(value, width, digits=3):
    if value is None or value == "":
        return "-".rjust(width)
    if isinstance(value, float):
        return f"{value:{width}.{digits}f}"
    return str(value)[:width].rjust(width)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--group", nargs="+", help="AiiDA group label(s)")
    source.add_argument("--pks", nargs="+", type=int, help="GwWorkChain PKs")
    parser.add_argument("--failed-only", action="store_true", help="only runs that did not finish ok")
    parser.add_argument("--csv", metavar="PATH", help="also write the report as CSV")
    args = parser.parse_args(argv)

    load_profile_from_config()
    from aiida import orm

    if args.pks:
        nodes = [orm.load_node(pk) for pk in args.pks]
    else:
        qb = orm.QueryBuilder().append(
            orm.WorkflowNode, tag="wc", filters={"attributes.process_label": "GwWorkChain"}, project="*"
        )
        qb.append(orm.Group, filters={"label": {"in": args.group}}, with_node="wc")
        qb.order_by({"wc": {"id": "asc"}})
        nodes = list({n.pk: n for (n,) in qb.iterall()}.values())

    rows = [row_for(n) for n in nodes]
    if args.failed_only:
        rows = [r for r in rows if r["reason"] != "ok"]

    print(f"{'PK':>7} {'formula':<14} {'n':>3} {'class':<6} {'comp':<6} {'reason':<9} {'slurm':<11} {'elapsed':>11} "
          f"{'RSS GB':>6} {'PBE':>6} {'SCF':>6} {'G0W0':>6} {'+SOC':>6} edges")
    for r in rows:
        print(f"{r['pk']:>7} {r['formula'][:14]:<14} {r['nsites']:>3} {r['class'][:6]:<6} {r['computer'][:6]:<6} "
              f"{r['reason']:<9} {r['slurm_state'][:11]:<11} {r['elapsed'][:11]:>11} {fmt(r['maxrss_gb'], 6, 1)} "
              f"{fmt(r['pbe_gap'], 6, 2)} {fmt(r['scf_gap'], 6, 2)} {fmt(r['g0w0_gap'], 6, 2)} {fmt(r['g0w0_soc_gap'], 6, 2)} "
              f"{'-' if r['edges_reliable'] is None else ('ok' if r['edges_reliable'] else '*')}")
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
