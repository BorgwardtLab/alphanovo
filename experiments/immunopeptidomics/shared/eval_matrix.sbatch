#!/bin/bash
#SBATCH -J evalmtx
#SBATCH -p p.hpcl93
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=0-49
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/logs/evalmtx_%A_%a.log
# Recompute every model's recall on every HLA-I and HLA-II benchmark, for BOTH ground-truth variants:
# the full search truth and the train/test-deleaked subset. One array task per (dataset, variant, model);
# the matrix comes from `deleak.py plan` so the array and the benchmark registry cannot drift.
#
# Full-variant tables land in <eval_dir>/, deleaked in <eval_dir>/deleaked/, under the same filenames, so
# a figure switches variant by switching one directory. Both are regenerated together because a stale
# full-GT table beside a fresh deleaked one is a silent inconsistency.
#
# Array size must equal `deleak.py plan --count` (50 for the current registry).
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
SHARED_DIR=experiments/immunopeptidomics/shared
IFS=$'\t' read -r DATASET VARIANT MODEL PRED GT OUT SHARED < <(
  uv run python -m experiments.immunopeptidomics.shared.deleak plan --index "$SLURM_ARRAY_TASK_ID"
)
echo "eval $DATASET/$VARIANT/$MODEL"
echo "  pred=$PRED"
echo "  gt=$GT"
echo "  out=$OUT"
echo "  shared runs=$SHARED ($(wc -l < "$SHARED") runs)"
uv run python "$SHARED_DIR/eval_model.py" "$PRED" "$GT" "$OUT" "$SHARED"
echo "DONE $DATASET/$VARIANT/$MODEL $(date +%T)"
