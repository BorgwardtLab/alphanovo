#!/bin/bash
#SBATCH --job-name=bootstrap-group
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-group.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-group.err
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
  echo "usage: $0 <group-manifest.csv> <model-cache-manifest.csv> [output-root]" >&2
  exit 64
fi

readonly GROUP_MANIFEST=$1
readonly MODEL_MANIFEST=$2
readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as a SLURM array}"
readonly BENCH="${BENCHMARK_SUITE_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"
readonly OUTPUT_ROOT="${3:-${BOOTSTRAP_OUTPUT_ROOT:-$BENCH/bootstrap/results/spectrum}}"
readonly REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root or set REPO_ROOT}}"
readonly NUM_REPLICATES=5000
readonly SEED=42
readonly CHUNK_SIZE=32

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
[ -f "$REPO/pyproject.toml" ] || { echo "invalid repository root: $REPO" >&2; exit 66; }
cd "$REPO"

exec env -u CONDA_PREFIX uv run --offline --frozen python \
  -m experiments.benchmark.bootstrap_metrics run-registered-group \
  "$GROUP_MANIFEST" "$MODEL_MANIFEST" "$TASK_ID" \
  "$OUTPUT_ROOT" \
  --num-replicates "$NUM_REPLICATES" \
  --seed "$SEED" \
  --chunk-size "$CHUNK_SIZE"
