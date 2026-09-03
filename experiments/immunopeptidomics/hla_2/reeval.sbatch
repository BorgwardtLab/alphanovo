#!/bin/bash
#SBATCH -J reeval
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH --array=0-14
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
CAMPAIGN=experiments.immunopeptidomics.shared.campaign

DS=(captan pxd6939 abelin)
MS=(alphanovo casanovo instanovo instanovoplus modanovo)
d=${DS[$((SLURM_ARRAY_TASK_ID / 5))]}
m=${MS[$((SLURM_ARRAY_TASK_ID % 5))]}

case "$d" in
  captan)  GT=$B/monoallelic_bench/captan_gt.parquet;  AN=$B/monoallelic_bench/predictions/captan ;;
  pxd6939) GT=$B/pxd6939_bench/pxd6939_gt.parquet;     AN=$(uv run python -m "$CAMPAIGN" hla2_pxd6939 alphanovo) ;;
  abelin)  GT=$B/abelin_bench/abelin_gt.parquet;       AN=$B/abelin_bench/predictions ;;
esac
PRED=$EXT/$d/predictions/$m; [ "$m" = alphanovo ] && PRED=$AN

if ls "$PRED"/*_predictions.csv >/dev/null 2>&1; then
  echo "reeval $d/$m"
  uv run python "$SHARED/eval_model.py" "$PRED" "$GT" "$EXT/$d/eval_$m"
else
  echo "skip $d/$m (no predictions)"
fi
