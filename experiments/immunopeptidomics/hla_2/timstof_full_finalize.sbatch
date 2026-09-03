#!/bin/bash
# timsTOF A375 HLA-II: adapt every model's raw output -> predictions/{model}, then the no-GT
# multi-model HLA-II binder comparison (AlphaNovo predictions reused via symlink).
#SBATCH -J tt_fin
#SBATCH -p p.hpcl94c
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH --nice=10000
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/timstof_bench/logs/ttfin_%j.out
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
W=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/timstof_bench
mkdir -p $W/predictions/alphanovo $W/predictions/casanovo $W/predictions/instanovo $W/predictions/instanovoplus $W/predictions/modanovo $W/predictions/primenovo

echo "=== alphanovo: symlink existing root predictions ==="
for f in $W/predictions/*_predictions.csv; do [ -s "$f" ] && ln -sf "$f" $W/predictions/alphanovo/$(basename "$f"); done
echo "=== adapt casanovo ==="
for f in $W/casanovo/*.mztab; do [ -s "$f" ] && uv run python $SHARED/external_to_predictions.py casanovo "$f" "$W/mgf" "$W/predictions/casanovo"; done
echo "=== adapt instanovo (base + plus) ==="
for f in $W/instanovo/*.csv; do [ -s "$f" ] || continue
  uv run python $SHARED/external_to_predictions.py instanovo "$f" "$W/mgf" "$W/predictions/instanovo" instanovo_predictions_beam_0 instanovo_prediction_log_probability
  uv run python $SHARED/external_to_predictions.py instanovo "$f" "$W/mgf" "$W/predictions/instanovoplus" instanovoplus_predictions instanovoplus_prediction_log_probability list
done
echo "=== adapt modanovo ==="
for f in $W/modanovo/*.mztab; do [ -s "$f" ] && uv run python $SHARED/external_to_predictions.py modanovo "$f" "$W/predictions/modanovo"; done
echo "=== adapt primenovo ==="
for f in $W/primenovo/*.tsv; do [ -s "$f" ] || continue; base=$(basename "$f" .tsv)
  uv run python $SHARED/external_to_predictions.py primenovo "$f" "$W/predictions/primenovo" "$base"; done

echo "=== multi-model HLA-II binder comparison ==="
uv run python $D/timstof_compare.py
echo "TIMSTOF COMPARE DONE $(date)"
