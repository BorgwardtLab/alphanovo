#!/bin/bash
#SBATCH -J pxdrnfin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/pxd6939/logs/rnovafin_%A.log
# Adapt raw stage-five predictions, then evaluate and compute class-II binder diagnostics.
# Native discovery filtering stays upstream; final peptide FDR is not applied.
set -euo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
WORK=$B/external_bench/pxd6939
IN=$WORK/mgf_rnova
GT=$B/pxd6939_bench/pxd6939_gt.parquet
mkdir -p "$WORK/predictions/rnova" "$WORK/logs"

echo "=== adapt raw RNovA stage five -> predictions/rnova $(date) ==="
shopt -s nullglob
for f in "$IN"/*_rnova_denovo_seq.csv; do
  uv run python "$SHARED/external_to_predictions.py" rnova "$f" "$WORK/predictions/rnova"
done

echo "=== recall eval $(date) ==="
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$WORK/predictions/rnova" "$GT" "$WORK/eval_rnova" --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}"

echo "PXD6939 RNOVA FINALIZE DONE $(date)"
