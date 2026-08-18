#!/usr/bin/env bash
# Re-run one matching-dependent BCR stage over the 1% DIA-confirmed candidate population.
#
# The gate keeps only (donor, peptide) pairs a paired DIA run identified at 1% FDR in that
# same donor, so a de novo sequence with no independent evidence cannot enter a specificity
# claim. Every stage that consumes the candidate set must be rerun with the same gate, or the
# nulls stop bounding the observed statistic they are compared against.
#
# Usage (resources differ per stage, so pass them on the command line):
#   sbatch --cpus-per-task=8  --mem=64G  --time=02:00:00 --export=ALL,STAGE=12 run_dia_confirmed.sbatch
#   sbatch --cpus-per-task=32 --mem=200G --time=08:00:00 --export=ALL,STAGE=13 run_dia_confirmed.sbatch
#   sbatch --cpus-per-task=8  --mem=96G  --time=08:00:00 --export=ALL,STAGE=16 run_dia_confirmed.sbatch
#SBATCH --job-name=plasma-dia-confirmed
#SBATCH --partition=p.hpcl94c
#SBATCH --output=%x_%j_stage%a.out
#SBATCH --error=%x_%j_stage%a.err
set -euo pipefail

: "${STAGE:?set STAGE to 12, 13 or 16 via --export=ALL,STAGE=<n>}"
FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
OUT="$FIGURE_DATA/plasma_bcr"
DIA_ROOT="${DIA_ROOT:-$FIGURE_DATA/dia_search/lab_cohort_holdout_per_run_mass_equiv}"
RESULTS="${RESULTS:-$OUT/results_dia_confirmed_peptdeep_retrained_2pp}"
MIN_LEN="${MIN_LEN:-9}"

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}/experiments/plasma/bcr"
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PLASMA_BCR_POOL_DIR="$OUT/pools_fulldepth"
export PLASMA_BCR_RESULTS_DIR="$RESULTS"
export PATH="$PWD/.pixi/envs/default/bin:$PATH"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

echo "stage=$STAGE results=$RESULTS min_len=$MIN_LEN workers=$WORKERS host=$(hostname) start=$(date -Is)"

case "$STAGE" in
  12)
    uv run --frozen python 12_depth_rarefaction.py \
      --min-len "$MIN_LEN" \
      --dia-confirmed-root "$DIA_ROOT" \
      --out-dir "$RESULTS/12_depth_rarefaction"
    ;;
  13)
    # Both nulls rerun the same matching, so both must see the same gated candidates.
    uv run --frozen python 13_matching_null.py \
      --min-len "$MIN_LEN" \
      --n-shuffles "${N_SHUFFLES:-200}" \
      --workers "$WORKERS" \
      --dia-confirmed-root "$DIA_ROOT" \
      --out-dir "$RESULTS/13_matching_null_len$MIN_LEN"
    ;;
  16)
    # Reads validated_candidates.tsv, so it inherits the gate from stage 05.
    uv run --frozen python 16_imgt_partition.py \
      --results-dir "$RESULTS" \
      --workers "$WORKERS"
    ;;
  *)
    echo "STAGE must be 12, 13 or 16, got: $STAGE" >&2
    exit 1
    ;;
esac

echo "end=$(date -Is)"
