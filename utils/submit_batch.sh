#!/bin/bash
# -----------------------------------------------------------------------------
# Submit one HT batch: all GW-ready structures of one MC2D JSON file into one AiiDA group.
#
# Usage (on casusvm, in ~/aiida-gw with the aiida environment active):
#   bash utils/submit_batch.sh <mc2d_*.json> <group> [--cluster otus|rosi] [--yes] [--force]
#
# Examples:
#   bash utils/submit_batch.sh structures_pbev1_20261204/mc2d_2elements_1.json gw2026_2el_1
#   bash utils/submit_batch.sh structures_pbev1_20261204/mc2d_3elements_1.json gw2026_3el_1 --cluster rosi
#
# Steps: pre-check (what runs / is skipped, resource classes, storage) -> confirmation -> submission
# with the same filters as the pilot (unsupported elements, odd electrons and FM/AFM entries are
# skipped) -> log in logs/submit_<group>_<timestamp>.log. A group that already contains workflows is
# refused unless --force is given, so a batch is never submitted twice by accident.
# -----------------------------------------------------------------------------
set -euo pipefail

JSON="${1:?usage: submit_batch.sh <mc2d_*.json> <group> [--cluster otus|rosi] [--yes] [--force]}"
GROUP="${2:?usage: submit_batch.sh <mc2d_*.json> <group> [--cluster otus|rosi] [--yes] [--force]}"
shift 2
CLUSTER=""
YES=0
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cluster) CLUSTER="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
done
[ -f "$JSON" ] || { echo "no such file: $JSON"; exit 1; }
command -v aiida-gw >/dev/null || { echo "aiida-gw not found: activate the aiida environment"; exit 1; }
CL_ARGS=()
[ -n "$CLUSTER" ] && CL_ARGS=(--cluster "$CLUSTER")

# Refuse to submit into a group that already holds workflows (re-submission of the same batch).
n_existing=$(python - "$GROUP" <<'EOF'
import sys
sys.path.insert(0, "utils")
from _common import load_profile_from_config
load_profile_from_config()
from aiida.orm import Group, WorkflowNode, QueryBuilder
qb = QueryBuilder().append(Group, filters={"label": sys.argv[1]}, tag="g").append(WorkflowNode, with_group="g")
print(qb.count())
EOF
)
if [ "$n_existing" -gt 0 ] && [ "$FORCE" -eq 0 ]; then
  echo "Group '$GROUP' already contains $n_existing workflows. Use another group name, or --force to add anyway."
  exit 1
fi

echo "=== pre-check: $JSON"
python -W ignore utils/precheck_ht.py "$JSON" --exclude-magnetic ${CLUSTER:+--cluster "$CLUSTER"} 2>&1 | grep -v "Layer thickness"

if [ "$YES" -eq 0 ]; then
  read -r -p "Submit these structures into group '$GROUP'${CLUSTER:+ on $CLUSTER}? [y/N] " answer
  [[ "$answer" =~ ^[Yy]$ ]] || { echo "not submitted"; exit 0; }
fi

mkdir -p logs
LOG="logs/submit_${GROUP}_$(date +%Y%m%d_%H%M%S).log"
aiida-gw "${CL_ARGS[@]}" run --mode gw --json-files "$JSON" --exclude-magnetic --max-structures 10000 \
    --run-group "$GROUP" 2>&1 | tee "$LOG" | grep -E "AiiDA profile|Submitted|Skipped|Error|structures"
echo "=== submitted $(grep -c 'Submitted GwWorkChain' "$LOG") workflows into '$GROUP' (log: $LOG)"
echo "Monitor:  python utils/group_summary.py --contains ${GROUP%_*}"
echo "          python utils/run_report.py --group $GROUP --failed-only"
