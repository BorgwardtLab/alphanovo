#!/bin/bash
# Rescore every competitor of one cell in a single pass, one array task per cell.
#
# Why this and not `rescore.sbatch`: that driver is per (model, cell) and calls `score_competitor`,
# which shells out to the `external_model_evals` CLI and computes the tool's FULL metric set --
# seventeen metrics including `test/mass_auc`, which re-derives every peptide match at twenty curve
# points. Measured on the 2026-08-20 allow-list rescore: 1 h+ per nine_species task and two
# OUT_OF_MEMORY kills at 32 G (PiHelixNovo2/five_leaked peaked at 28.6 G).
#
# `score_cell.score_cell` is the path the suite actually publishes from. It restricts to
# `PUBLISHED_METRIC_NAMES` and parses each species' ground truth ONCE for all models instead of
# once per model, so a cell costs one parse rather than eleven. It emits the same two-column schema
# the published metrics carry, and writes the per-PSM tables in the same pass.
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
