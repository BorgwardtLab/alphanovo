#!/bin/bash
#SBATCH -J rnovaadapt
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 06:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/rnovaadapt_%A.log
# Adapt all raw stage-five peptides. The native discovery path-quality filter is
# retained upstream; final peptide FDR selection is not a benchmark endpoint.
set -euo pipefail
REPO=${REPO:-$(git rev-parse --show-toplevel)}
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
IN=$BENCH/mgf_rnova
SHARED=experiments/immunopeptidomics/shared

echo "=== adapt RNovA -> predictions $(date) ==="
cd "$REPO"
mkdir -p "$BENCH/predictions/rnova"
shopt -s nullglob
for f in "$IN"/*_rnova_denovo_seq.csv; do
  uv run python "$SHARED/external_to_predictions.py" rnova "$f" "$BENCH/predictions/rnova"
done

echo "=== recall eval (eval_rnova_overall.csv / _curve.csv) $(date) ==="
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$BENCH/predictions/rnova" "$BENCH/pxd6939_hla1_gt.parquet" "$BENCH/eval_rnova" --cohort-path "${COHORT_PATH:-$BENCH/input_cohort.json}"
echo "RNOVA HLA1 RAW STAGE-FIVE PREDICTIONS + EVAL DONE $(date)"
