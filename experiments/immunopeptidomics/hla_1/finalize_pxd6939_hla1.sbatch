#!/bin/bash
#SBATCH -J hla1fin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 16:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/finalize_%A.log
# PXD006939 HLA-I results tail: adapt each model's raw output to predictions and
# score PTM-aware reference recall. Writes eval_<model>_* under the bench dir.
set -euo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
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
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$ALPHANOVO_PRED" "$GT" "$BENCH/eval_alphanovo" \
  --cohort-path "${COHORT_PATH:-$BENCH/input_cohort.json}" \
  --alphabet-contract "$(uv run --no-sync python -m "$CAMPAIGN" hla1_pxd6939 --alphabet-contract alphanovo)"
for m in casanovo instanovoplus modanovo primenovo; do
  uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$BENCH/predictions_$m" "$GT" "$BENCH/eval_$m" --cohort-path "${COHORT_PATH:-$BENCH/input_cohort.json}"
done

echo "HLA1 FINALIZE DONE $(date +%T)"
