#!/bin/bash
#SBATCH -J xfinal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
set -euo pipefail
cd "$REPO"
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
mkdir -p "$WORK/predictions/casanovo" "$WORK/predictions/instanovo" "$WORK/predictions/instanovoplus"

echo "=== adapt casanovo ==="
for mztab in "$WORK"/casanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" casanovo "$mztab" "$MGF_DIR" "$WORK/predictions/casanovo"
done
echo "=== adapt instanovo (base + plus) ==="
for csv in "$WORK"/instanovo/grp*.csv; do
  [ -s "$csv" ] || continue
  uv run python "$SHARED/external_to_predictions.py" instanovo "$csv" "$MGF_DIR" "$WORK/predictions/instanovo" \
      instanovo_predictions_beam_0 instanovo_prediction_log_probability
  uv run python "$SHARED/external_to_predictions.py" instanovo "$csv" "$MGF_DIR" "$WORK/predictions/instanovoplus" \
      instanovoplus_predictions instanovoplus_prediction_log_probability list
done

echo "=== eval (fair left-join) per model ==="
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$WORK/predictions/casanovo" "$GT" "$WORK/eval_casanovo" --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}"
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$WORK/predictions/instanovo" "$GT" "$WORK/eval_instanovo" --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}"
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$WORK/predictions/instanovoplus" "$GT" "$WORK/eval_instanovoplus" --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}"
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$ALPHANOVO_PRED" "$GT" "$WORK/eval_alphanovo" \
  --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}" --alphabet-contract "${ALPHABET_CONTRACT:?set ALPHABET_CONTRACT to the saved alphabet JSON}"
echo "FINALIZE DONE $(date +%T)"
