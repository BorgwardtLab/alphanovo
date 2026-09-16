#!/bin/bash
#SBATCH --job-name=scoring-audit
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --array=0-18%19
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/scoring_audit/%A_%a.out
#SBATCH --error=outputs/scoring_audit/%A_%a.err
set -euo pipefail

if (( $# != 3 )); then
  echo "usage: sbatch $0 <frozen-source-root> <original-audit-results> <new-output-root>" >&2
  exit 64
fi

readonly AUDIT_REPO="${SLURM_SUBMIT_DIR:?submit from the repository root}"
readonly AUDIT_TASK="${SLURM_ARRAY_TASK_ID:?submit as an array}"
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK * 2 ))
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1
cd "$AUDIT_REPO"

exec uv run --offline --no-sync --python "$AUDIT_REPO/.venv/bin/python" python -B -c \
  'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name="__main__")' \
  "$1" "$AUDIT_REPO/experiments/benchmark/audit_scoring.py" evaluate-species "$AUDIT_TASK" \
  --source-root "$1" --baseline-root "$2" --output-root "$3"
