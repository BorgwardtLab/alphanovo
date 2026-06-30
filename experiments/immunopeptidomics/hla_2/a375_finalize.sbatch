#!/bin/bash
# A375 HLA-I (no GT): adapt every model's raw output -> predictions/{model}, then the no-GT comparison.
#SBATCH -J a375fin
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
W=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai
MGF=$W/mgf
mkdir -p $W/predictions/{casanovo,instanovo,instanovoplus,modanovo,primenovo,rnova}

echo "=== adapt casanovo ==="
for f in $W/casanovo/*.mztab; do [ -s "$f" ] && uv run python $SHARED/external_to_predictions.py casanovo "$f" "$MGF" "$W/predictions/casanovo"; done
echo "=== adapt instanovo (base + plus) ==="
for f in $W/instanovo/*.csv; do [ -s "$f" ] || continue
  uv run python $SHARED/external_to_predictions.py instanovo "$f" "$MGF" "$W/predictions/instanovo" instanovo_predictions_beam_0 instanovo_prediction_log_probability
  uv run python $SHARED/external_to_predictions.py instanovo "$f" "$MGF" "$W/predictions/instanovoplus" instanovoplus_predictions instanovoplus_prediction_log_probability list
done
echo "=== adapt modanovo ==="
for f in $W/modanovo/*.mztab; do [ -s "$f" ] && uv run python $SHARED/external_to_predictions.py modanovo "$f" "$W/predictions/modanovo"; done
echo "=== adapt primenovo ==="
for f in $W/primenovo/*.tsv; do [ -s "$f" ] || continue; base=$(basename "$f" .tsv)
  uv run python $SHARED/external_to_predictions.py primenovo "$f" "$W/predictions/primenovo" "$base"; done
echo "=== adapt rnova ==="
for f in $MGF/*_rnova_denovo_seq001fdr.csv; do [ -s "$f" ] && uv run python $SHARED/external_to_predictions.py rnova "$f" "$W/predictions/rnova"; done

echo "=== no-GT comparison (counts + NetMHCpan binder + agreement) ==="
uv run python $D/a375_eval.py
echo "A375 DONE $(date)"
