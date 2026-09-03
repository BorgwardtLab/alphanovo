#!/bin/bash
#SBATCH -J hla1fin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 16:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/finalize_%A.log
# PXD006939 HLA-I results tail: adapt each model's raw output to predictions, eval GT recall, and score
# NetMHCpan-4.2 per-model binder recovery (best %Rank_EL over each sample's A/B/C). Writes eval_<model>_*
# and binder_<model>.csv under the bench dir.
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
SHARED=experiments/immunopeptidomics/shared
CAMPAIGN=experiments.immunopeptidomics.shared.campaign
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
GT=$BENCH/pxd6939_hla1_gt.parquet
MGF=$BENCH/mgf_labeled
ALPHANOVO_PRED=$(uv run python -m "$CAMPAIGN" hla1_pxd6939 alphanovo)

echo "=== adapt ==="
rm -rf $BENCH/predictions_{casanovo,instanovoplus,modanovo,primenovo}
mkdir -p $BENCH/predictions_{casanovo,instanovoplus,modanovo,primenovo}
for m in "$BENCH"/casanovo/grp*.mztab; do [ -s "$m" ] && uv run python "$SHARED/external_to_predictions.py" casanovo "$m" "$MGF" "$BENCH/predictions_casanovo"; done
for c in "$BENCH"/instanovo/grp*.csv; do [ -s "$c" ] && uv run python "$SHARED/external_to_predictions.py" instanovo "$c" "$MGF" "$BENCH/predictions_instanovoplus" instanovoplus_predictions instanovoplus_prediction_log_probability list; done
for m in "$BENCH"/modanovo/grp*.mztab; do [ -s "$m" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$m" "$BENCH/predictions_modanovo"; done
for t in "$BENCH"/primenovo/*.tsv; do [ -s "$t" ] && uv run python "$SHARED/external_to_predictions.py" primenovo "$t" "$BENCH/predictions_primenovo" "$(basename "$t" .tsv)"; done

echo "=== eval (GT recall) ==="
uv run python "$SHARED/eval_model.py" "$ALPHANOVO_PRED" "$GT" "$BENCH/eval_alphanovo"
for m in casanovo instanovoplus modanovo primenovo; do
  uv run python "$SHARED/eval_model.py" "$BENCH/predictions_$m" "$GT" "$BENCH/eval_$m"
done

echo "=== NetMHCpan-4.2 binder recovery ==="
for m in alphanovo casanovo instanovoplus modanovo primenovo; do
  uv run python "$SHARED/binder_recovery_classI.py" "$m" "$BENCH/binder_$m.csv" || echo "binder $m FAILED"
done
echo "HLA1 FINALIZE DONE $(date +%T)"
