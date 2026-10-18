#!/bin/bash
#SBATCH --job-name=bootstrap-cache
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-cache.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/bootstrap/logs/%A_%a-cache.err
set -euo pipefail

if (( $# != 1 )); then
  echo "usage: $0 <model-cell-species.tsv>" >&2
  exit 64
fi
readonly MANIFEST=$1
readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as a SLURM array}"
IFS=$'\t' read -r MODEL CELL SPECIES EXTRA < <(sed -n "$((TASK_ID + 1))p" "$MANIFEST")
if [[ -z "${MODEL:-}" || -z "${CELL:-}" || -z "${SPECIES:-}" || -n "${EXTRA:-}" ]]; then
  echo "invalid or missing manifest row for task $TASK_ID" >&2
  exit 65
fi

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
exec env -u CONDA_PREFIX uv run --offline --frozen python \
  -m experiments.benchmark.bootstrap_metrics build-registered-cache \
  "$MODEL" "$CELL" "$SPECIES"
