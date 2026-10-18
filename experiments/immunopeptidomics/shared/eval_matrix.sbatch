#!/bin/bash
#SBATCH -J evalmtx
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=0-95
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/logs/evalmtx_%A_%a.log
# Recompute every model's recall on every HLA-I and HLA-II benchmark, for BOTH ground-truth variants:
# the full search truth and the train/test-deleaked subset. One array task per (dataset, variant, model);
# the matrix comes from `deleak.py plan` so the array and the benchmark registry cannot drift.
#
# Full-variant tables land in <eval_dir>/, deleaked in <eval_dir>/deleaked/, under the same filenames, so
# a figure switches variant by switching one directory. Both are regenerated together because a stale
# full-GT table beside a fresh deleaked one is a silent inconsistency.
#
# The array bound and the registry MUST agree. `plan` indexes rows positionally, so an array that is
# too small silently skips the tail -- registering a model adds 4 rows (2 benchmarks x 2 GT variants)
# and would leave the last models unscored with no error anywhere. Submit with the bound derived:
#   n=$(uv run python -m experiments.immunopeptidomics.shared.deleak plan --count)
#   sbatch --array=0-$((n - 1)) experiments/immunopeptidomics/shared/eval_matrix.sbatch
# The default above is only a convenience; the guard below is what actually prevents the drift.
#
# EVAL_SUBSET=1 opts out of that guard for a deliberate partial re-run of named indices, e.g. after
# re-adapting one model's predictions:
#   sbatch --array=2,14 --export=ALL,EVAL_SUBSET=1 .../eval_matrix.sbatch
# It is opt-in and explicit on purpose: a silently-tolerated short array is exactly the drift the
# guard exists to catch, so the two cases must not be distinguished by a heuristic.
#
# EVAL_REPO selects the worktree. It must be the one whose deleak.py holds the registry you intend to
# score: the matrix, the prediction dirs and the shared-run denominator all come from that file, so
# scoring from a worktree on another branch silently evaluates a different set of models.
set -euo pipefail
REPO="${EVAL_REPO:-${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
EXPECTED=$(uv run python -m experiments.immunopeptidomics.shared.deleak plan --count)
if [[ "${EVAL_SUBSET:-0}" != "1" && "${SLURM_ARRAY_TASK_COUNT:-0}" -ne "$EXPECTED" ]]; then
  echo "FAILED: array has ${SLURM_ARRAY_TASK_COUNT:-0} tasks but the registry needs $EXPECTED; resubmit with --array=0-$((EXPECTED - 1)), or set EVAL_SUBSET=1 for a deliberate partial re-run" >&2
  exit 1
fi
if [[ "$SLURM_ARRAY_TASK_ID" -ge "$EXPECTED" ]]; then
  echo "FAILED: task $SLURM_ARRAY_TASK_ID is outside the $EXPECTED-row registry matrix" >&2
  exit 1
fi
IFS=$'\t' read -r DATASET VARIANT MODEL PRED GT OUT SHARED COHORT < <(
  uv run python -m experiments.immunopeptidomics.shared.deleak plan --index "$SLURM_ARRAY_TASK_ID"
)
echo "eval $DATASET/$VARIANT/$MODEL"
echo "  pred=$PRED"
echo "  gt=$GT"
echo "  out=$OUT"
echo "  shared runs=$SHARED ($(wc -l < "$SHARED") runs)"
ALPHABET=$(uv run python -m experiments.immunopeptidomics.shared.campaign "$DATASET" --alphabet-contract "$MODEL")
if [ -n "$ALPHABET" ]; then
  uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$PRED" "$GT" "$OUT" --rawbase-file "$SHARED" --cohort-path "$COHORT" --alphabet-contract "$ALPHABET"
else
  uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$PRED" "$GT" "$OUT" --rawbase-file "$SHARED" --cohort-path "$COHORT"
fi
echo "DONE $DATASET/$VARIANT/$MODEL $(date +%T)"
