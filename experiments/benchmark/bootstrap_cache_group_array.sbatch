#!/bin/bash
#SBATCH --job-name=bootstrap-cache-group
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-cache-group.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-cache-group.err
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 <group-manifest.csv>" >&2
  exit 64
fi

readonly GROUP_MANIFEST=$1
readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as a SLURM array}"
readonly REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root or set REPO_ROOT}}"

[ -f "$REPO/pyproject.toml" ] || { echo "invalid repository root: $REPO" >&2; exit 66; }
[ -f "$GROUP_MANIFEST" ] || { echo "missing group manifest: $GROUP_MANIFEST" >&2; exit 66; }
cd "$REPO"

exec env -u CONDA_PREFIX uv run --offline --frozen python \
  -m experiments.benchmark.bootstrap_metrics build-registered-cache-group \
  "$GROUP_MANIFEST" "$TASK_ID"
