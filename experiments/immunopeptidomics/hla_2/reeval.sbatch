#!/bin/bash
#SBATCH -J reeval
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH --array=0-4
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
CAMPAIGN=experiments.immunopeptidomics.shared.campaign

d=pxd6939
MS=(alphanovo casanovo instanovo instanovoplus modanovo)
m=${MS[$SLURM_ARRAY_TASK_ID]}

GT=$B/pxd6939_bench/pxd6939_gt.parquet
AN=$(uv run python -m "$CAMPAIGN" hla2_pxd6939 alphanovo)
PRED=$EXT/$d/predictions/$m; [ "$m" = alphanovo ] && PRED=$AN

if ls "$PRED"/*_predictions.csv >/dev/null 2>&1; then
  echo "reeval $d/$m"
  EVAL_ARGS=(--cohort-path "${COHORT_PATH:-$EXT/$d/input_cohort.json}")
  if [ "$m" = alphanovo ]; then
    EVAL_ARGS+=(--alphabet-contract "$(uv run --no-sync python -m "$CAMPAIGN" "hla2_$d" --alphabet-contract alphanovo)")
  fi
  uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$PRED" "$GT" "$EXT/$d/eval_$m" "${EVAL_ARGS[@]}"
else
  echo "skip $d/$m (no predictions)"
fi
