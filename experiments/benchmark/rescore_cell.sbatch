#!/bin/bash
# Rescore every competitor of one cell in a single pass, one array task per cell.
#
# `score_cell.score_cell` uses each model's published metric policy and shares one ground-truth
# parse per species across competitors. It writes metrics and per-PSM tables together, avoiding
# the repeated target parsing of per-model submissions through `rescore.sbatch`.
#SBATCH --job-name=rescore_cell
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --array=0-2%3
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rescore_cell_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rescore_cell_%A_%a.err
set -euo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root or set REPO_ROOT}}"
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
# Share provenance digests with every other suite job: the MGFs are immutable and re-hashing them
# costs minutes per run.
export BENCHMARK_HASH_CACHE="${BENCHMARK_HASH_CACHE:-$BENCH/cache/file_digests.sqlite}"

# Cells are an input, not a property of the driver: the published set is the three species cells,
# and a run that also spans ptm_holdout passes it in rather than forking this script.
read -r -a CELLS <<< "${BENCH_CELLS:-five_deleaked five_leaked nine_species}"
CELL=${CELLS[$SLURM_ARRAY_TASK_ID]}
WORKERS="${SCORE_WORKERS:-4}"
if [[ ! "$WORKERS" =~ ^[1-9][0-9]*$ ]] || (( WORKERS > ${SLURM_CPUS_PER_TASK:-1} )); then
  echo "invalid SCORE_WORKERS=$WORKERS for SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}" >&2
  exit 64
fi

[ -f "$REPO/pyproject.toml" ] || { echo "invalid repository root: $REPO" >&2; exit 66; }
cd "$REPO"
echo "[$(date +%H:%M:%S)] rescoring cell $CELL on $(hostname)"
uv run --frozen python -m experiments.benchmark.score_cell "$CELL" --workers "$WORKERS"
echo "[$(date +%H:%M:%S)] done $CELL"
