#!/bin/bash
# Per-cell audit of what the alphabet-derived allow-list does to competitor ground-truth retention.
#
# One array task per registered cell so the three run concurrently; nine_species is 769,849 spectra
# and dominates, so serialising them would triple the wall clock for no reason. CPU-only: the cost
# is parsing every ground-truth SEQ= twice, once per allow-list.
#SBATCH --job-name=allowlist_audit
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --array=0-2%3
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/allowlist_audit_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/allowlist_audit_%A_%a.err
set -euo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
OUT=${OUT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/audit/allowlist}
CELLS=(five_deleaked five_leaked nine_species)
CELL=${CELLS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
mkdir -p "$OUT"
echo "[$(date +%H:%M:%S)] auditing $CELL"
# Single-command Typer app: the command name collapses away, so the cell is the first positional.
uv run --frozen python -m experiments.benchmark.audit_allowlist_impact "$CELL" --out "$OUT/$CELL.json"
echo "[$(date +%H:%M:%S)] done $CELL"
