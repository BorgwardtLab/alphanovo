#!/usr/bin/env bash
# E6: AlphaNovo recovery of individual WGS germline variants from plasma de novo peptides.
#
# Scans the canonical candidate population -- 1% DIA-confirmed non-canonical AlphaNovo calls,
# matched through mass-equivalent substitutions -- against each WGS donor's mutated proteins,
# builds the recovery matrix, derives the positional Ind{N}<->s{N} mapping (anchored by
# cohort-private variants), and renders the recovery panel. Light (variant pools ~2 MB).
#
# Usage: submit from the repo root (the script cd's to experiments/plasma/bcr itself, so a
# bare-filename submission from within that directory would cd into it twice):
#   sbatch experiments/plasma/bcr/run_wgs_variants.sbatch
#
# The DIA gate is not optional: it is what makes these peptides de novo calls with independent
# evidence, so DIA_ROOT only re-points it at another finalized cohort. Set MASS_EQUIV= (empty)
# for an exact-matching comparison, and point RESULTS at a separate tree so a comparison run
# never lands in the canonical tree's 21_wgs_variants directory.
#SBATCH --job-name=pbcr_wgs
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
OUT="$FIGURE_DATA/plasma_bcr"
RESULTS="${RESULTS:-$OUT/results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv}"
DIA_ROOT="${DIA_ROOT:-$FIGURE_DATA/dia_search/lab_cohort_holdout_per_run_mass_equiv}"
MIN_LEN="${MIN_LEN:-9}"
MASS_EQUIV="${MASS_EQUIV-1}"
# The stage defaults to --mass-equiv, so the comparison run has to say --exact out loud.
if [ -n "$MASS_EQUIV" ]; then
  MASS_EQUIV_FLAG=(--mass-equiv)
else
  MASS_EQUIV_FLAG=(--exact)
fi

# Resolve the repo root from wherever sbatch was invoked, so submitting from the repo root
# and from this script's own directory both land in the same place.
cd "$(cd "${SLURM_SUBMIT_DIR:-.}" && git rev-parse --show-toplevel)/experiments/plasma/bcr"
export PYTHONUNBUFFERED=1
export PLASMA_BCR_SOURCE="${PLASMA_BCR_SOURCE:-/fs/pool/pool-mann-projects/Johannes/Plasma_BCR}"
export PLASMA_BCR_WGS="${PLASMA_BCR_WGS:-/fs/pool/pool-mann-borgwardt/alphanovo/wgs}"
export PLASMA_BCR_RESULTS_DIR="$RESULTS"

echo "results=$RESULTS min_len=$MIN_LEN mass_equiv=${MASS_EQUIV:-0} host=$(hostname) start=$(date -Is)"

uv run --frozen python wgs_variant_recovery.py recover \
  --min-len "$MIN_LEN" \
  --dia-confirmed-root "$DIA_ROOT" \
  --out-dir "$RESULTS/21_wgs_variants" \
  --mapping positional \
  "${MASS_EQUIV_FLAG[@]}"
uv run --frozen python wgs_variant_figure.py \
  --results-dir "$RESULTS" \
  --figures-dir "$RESULTS/figures"

echo "end=$(date -Is)"
