#!/bin/bash
#SBATCH -J captan_curves
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 04:00:00
#SBATCH --array=0-4%3
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/captan/logs/captan_curves_%a.out
#SBATCH -e /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/captan/logs/captan_curves_%a.err
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
SHARED=experiments/immunopeptidomics/shared

# Re-run the CAPTAn eval per model so eval_model.py also persists _per_allele_curve.csv (the per-spectrum
# scored table `m` isn't cached; this reads the raw predictions once and dumps the per-allele sweep).
MS=(alphanovo instanovoplus casanovo modanovo primenovo)
m=${MS[$SLURM_ARRAY_TASK_ID]}
GT=$B/monoallelic_bench/captan_gt.parquet
PRED=$B/external_bench/captan/predictions/$m
[ "$m" = alphanovo ] && PRED=$B/monoallelic_bench/predictions/captan

if ls "$PRED"/*_predictions.csv >/dev/null 2>&1; then
  echo "reeval captan/$m -> per-allele curve"
  uv run python "$SHARED/eval_model.py" "$PRED" "$GT" "$B/external_bench/captan/eval_$m"
else
  echo "skip captan/$m (no predictions in $PRED)"
fi
