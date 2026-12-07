#!/usr/bin/env python3
"""Classify failed GwWorkChains and resubmit them with the current configuration.

Every failed workflow is classified (see ``_common.classify``):

  no_output  CP2K job left no aiida.out (cluster outage, scancel) -> safe to resubmit as is
  oom        killed for exceeding memory                           -> needs bigger resources
  timeout    killed at the walltime limit                          -> needs more time/cores
  scf        SCF did not converge (calcjob exit 450)               -> needs SCF settings
  other      anything else (CP2K abort, input error)               -> inspect first

Resubmissions are fresh GwWorkChains with the same structure, protocol and band-structure path,
but with a fresh snapshot of the *current* ``config.toml`` and the code of the selected cluster,
so fixed settings and the size-dependent resource classes apply. The old node gets the extra
``resubmitted_as`` and the new one ``resubmit_of``; already resubmitted workflows are skipped
unless ``--force`` is given.

Examples (from the repository root, in the aiida environment):

    python utils/resubmit.py --group gw2026_2el_1                       # list failures by reason
    python utils/resubmit.py --group gw2026_2el_1 --reason no_output oom --to-group gw2026_2el_1 --dry-run
    python utils/resubmit.py --group gw2026_2el_1 --reason oom --to-group gw2026_2el_1 --cluster rosi
    python utils/resubmit.py --pks 448 453 --to-group gw2026_pilot
    python utils/resubmit.py --group gw2026_2el_1 --reason scf --keep-config   # identical inputs
"""

from __future__ import annotations

import argparse
import collections
import sys

from _common import FAILURE_REASONS, classify, load_profile_from_config

WORKCHAIN_LABEL = "GwWorkChain"


def failed_workflows(groups=None, pks=None):
    """Terminated, not-ok GwWorkChains from explicit PKs or from groups."""
    from aiida import orm

    if pks:
        for pk in pks:
            node = orm.load_node(pk)
            if node.process_label != WORKCHAIN_LABEL:
                print(f"{pk}: {node.process_label} is not a {WORKCHAIN_LABEL}, skipped", file=sys.stderr)
            elif not node.is_terminated:
                print(f"{pk}: still running, skipped", file=sys.stderr)
            elif node.is_finished_ok:
                print(f"{pk}: finished ok, skipped", file=sys.stderr)
            else:
                yield node
        return
    qb = orm.QueryBuilder().append(
        orm.WorkflowNode,
        tag="wc",
        filters={
            "attributes.process_label": WORKCHAIN_LABEL,
            "or": [
                {"attributes.process_state": {"in": ["excepted", "killed"]}},
                {"and": [{"attributes.process_state": "finished"}, {"attributes.exit_status": {">": 0}}]},
            ],
        },
        project="*",
    )
    qb.append(orm.Group, filters={"label": {"in": list(groups)}}, with_node="wc")
    qb.order_by({"wc": {"id": "asc"}})
    seen = set()
    for (node,) in qb.iterall():
        if node.pk not in seen:
            seen.add(node.pk)
            yield node


def resubmit(node, config, code, to_group=None, keep_config=False, dry_run=False):
    """Submit a fresh GwWorkChain for *node*; return the new node (None on dry run)."""
    from aiida.engine import submit
    from aiida.orm import Dict

    builder = node.process_class.get_builder()
    for port in node.inputs:
        if port in ("config", "code") and not keep_config:
            continue
        builder[port] = node.inputs[port]
    if not keep_config:
        builder.code = code
        builder.config = Dict(dict=config.model_dump())
    if dry_run:
        return None
    new = submit(builder)
    new.base.extras.set("resubmit_of", node.pk)
    node.base.extras.set("resubmitted_as", node.base.extras.get("resubmitted_as", []) + [new.pk])
    if to_group is not None:
        to_group.add_nodes([new])
    return new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--group", nargs="+", help="AiiDA group label(s) to scan for failed GwWorkChains")
    source.add_argument("--pks", nargs="+", type=int, help="explicit GwWorkChain PKs")
    parser.add_argument(
        "--reason", nargs="+", choices=[r for r in FAILURE_REASONS if r not in ("running", "ok")],
        help="resubmit only failures of these kinds (default with --group: list only, submit nothing; "
        "with --pks: resubmit regardless of reason)",
    )
    parser.add_argument("--to-group", help="add the new workflows to this group (created if missing)")
    parser.add_argument("--cluster", help="config.toml [clusters.<name>] to use (default: default_cluster)")
    parser.add_argument("--keep-config", action="store_true",
                        help="reuse the stored config snapshot and code (identical inputs)")
    parser.add_argument("--force", action="store_true", help="also resubmit workflows resubmitted before")
    parser.add_argument("--dry-run", action="store_true", help="show what would be submitted")
    args = parser.parse_args(argv)

    config = load_profile_from_config(args.cluster)
    from aiida import orm

    rows = [(node, classify(node)) for node in failed_workflows(args.group, args.pks)]
    counts = collections.Counter(reason for _, reason in rows)
    print(f"failed GwWorkChains: {len(rows)}  " + "  ".join(f"{r}={counts[r]}" for r in FAILURE_REASONS if counts[r]))
    for node, reason in rows:
        s = node.inputs.structure
        done = node.base.extras.get("resubmitted_as", None)
        print(f"  {node.pk:>7}  {reason:<9}  {s.get_formula():<16} {len(s.sites):>3} atoms"
              + (f"  (already resubmitted as {done})" if done else ""))

    if args.pks:
        selected = [(n, r) for n, r in rows if not args.reason or r in args.reason]
    elif args.reason:
        selected = [(n, r) for n, r in rows if r in args.reason]
    else:
        print("\nNothing submitted: choose failures with --reason (and preferably --dry-run first).")
        return 0
    selected = [(n, r) for n, r in selected if args.force or not n.base.extras.get("resubmitted_as", None)]
    if not selected:
        print("\nNo workflows selected for resubmission.")
        return 0

    code = orm.load_code(config.code_label)
    to_group = orm.Group.collection.get_or_create(label=args.to_group)[0] if args.to_group and not args.dry_run else None
    print(f"\n{'Would resubmit' if args.dry_run else 'Resubmitting'} {len(selected)} workflow(s) "
          f"on cluster {config.cluster or '-'} with code {config.code_label}"
          + (" (stored config kept)" if args.keep_config else " (current config.toml)"))
    for node, reason in selected:
        new = resubmit(node, config, code, to_group, keep_config=args.keep_config, dry_run=args.dry_run)
        rc = config.resource_class_for(len(node.inputs.structure.sites))
        print(f"  {node.pk:>7} ({reason}) -> {new.pk if new else 'dry-run'}  [resource class {rc.name if rc else '-'}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
