#!/bin/bash
#SBATCH --job-name=tokenization-audit
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --array=0-18%19
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/tokenization_audit/%A_%a.out
#SBATCH --error=outputs/tokenization_audit/%A_%a.err
set -euo pipefail

if (( $# != 3 )); then
  echo "usage: sbatch $0 <before-source-root> <after-source-root> <new-output-root>" >&2
  exit 64
fi

readonly AUDIT_REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
readonly AUDIT_TASK="${SLURM_ARRAY_TASK_ID:?submit as an array}"
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK * 2 ))
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$AUDIT_REPO"
cd "$AUDIT_REPO"

exec uv run --offline --no-sync --python "$AUDIT_REPO/.venv/bin/python" python -B "$AUDIT_REPO/experiments/benchmark/audit_tokenization.py" \
  run-species "$AUDIT_TASK" --before-root "$1" --after-root "$2" --output-root "$3"
