#!/usr/bin/env bash
# Re-run one matching-dependent BCR stage over the 1% DIA-confirmed candidate population.
#
# The gate keeps only (donor, peptide) pairs a paired DIA run identified at 1% FDR in that
# same donor, so a de novo sequence with no independent evidence cannot enter a specificity
# claim. Every stage that consumes the candidate set must be rerun with the same gate, or its
# counts describe a different population from the one the figures quote.
#
# Usage: submit from the repo root (the script cd's to experiments/plasma/bcr itself, so a
# bare-filename submission from within that directory would cd into it twice):
#   sbatch --cpus-per-task=8 --mem=64G --time=02:00:00 --export=ALL,STAGE=12 experiments/plasma/bcr/run_dia_confirmed.sbatch
#   sbatch --cpus-per-task=8 --mem=96G --time=08:00:00 --export=ALL,STAGE=16 experiments/plasma/bcr/run_dia_confirmed.sbatch
#
# Both stages default to mass-equivalent matching and to the gated mass-equiv results tree,
# i.e. the canonical population. Set MASS_EQUIV= (empty) to fall back to exact matching as a
# comparison, and point RESULTS at a separate tree so a comparison rerun never lands in the
# canonical tree's directories:
#   sbatch --cpus-per-task=8 --mem=64G --time=02:00:00 \
#     --export=ALL,STAGE=12,MASS_EQUIV=,RESULTS=.../results_dia_confirmed_exact \
#     experiments/plasma/bcr/run_dia_confirmed.sbatch
#
# The DIA-confirmed gate is what makes the candidates de novo calls with independent
# evidence. Setting DIA_ROOT to the empty string drops it, which yields an ungated
# comparison population only (e.g. every DIA-NN identification, no AlphaNovo requirement)
# and must never be used for a specificity claim:
#   sbatch ... --export=ALL,STAGE=12,DIA_ROOT=,RESULTS=.../results_any_hit_... \
#     experiments/plasma/bcr/run_dia_confirmed.sbatch
#SBATCH --job-name=plasma-dia-confirmed
#SBATCH --partition=p.hpcl94c
#SBATCH --output=%x_%j_stage%a.out
#SBATCH --error=%x_%j_stage%a.err
set -euo pipefail

: "${STAGE:?set STAGE to 12 or 16 via --export=ALL,STAGE=<n>}"
FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
OUT="$FIGURE_DATA/plasma_bcr"
DIA_ROOT="${DIA_ROOT-$FIGURE_DATA/dia_search/lab_cohort_jbd_epoch08_per_run}"
RESULTS="${RESULTS:-$OUT/results_dia_confirmed_joint_bidirectional_epoch08_mass_equiv}"
MASS_EQUIV="${MASS_EQUIV-1}"
# The stages default to --mass-equiv, so the comparison run has to say --exact out loud.
if [ -n "$MASS_EQUIV" ]; then
  MASS_EQUIV_FLAG=(--mass-equiv)
else
  MASS_EQUIV_FLAG=(--exact)
fi
DIA_GATE_FLAG=()
if [ -n "$DIA_ROOT" ]; then
  DIA_GATE_FLAG=(--dia-confirmed-root "$DIA_ROOT")
fi

# Resolve the repo root from wherever sbatch was invoked. Appending the subpath to
# SLURM_SUBMIT_DIR only worked when submitting from the repo root; submitting from this
# script's own directory doubled the path and killed the job on the cd under set -e.
cd "$(cd "${SLURM_SUBMIT_DIR:-.}" && git rev-parse --show-toplevel)/experiments/plasma/bcr"
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PLASMA_BCR_POOL_DIR="$OUT/pools_fulldepth"
export PLASMA_BCR_RESULTS_DIR="$RESULTS"
export PATH="$PWD/.pixi/envs/default/bin:$PATH"

echo "stage=$STAGE results=$RESULTS mass_equiv=${MASS_EQUIV:-0} host=$(hostname) start=$(date -Is)"

case "$STAGE" in
  12)
    uv run --frozen python 12_depth_rarefaction.py \
      "${DIA_GATE_FLAG[@]}" \
      --out-dir "$RESULTS/12_depth_rarefaction" \
      "${MASS_EQUIV_FLAG[@]}"
    ;;
  16)
    # Reads validated_candidates.tsv, so it inherits the gate from stage 05. Descriptive
    # only: it does no matching of its own, so it takes no matching-relation flag.
    uv run --frozen python 16_imgt_partition.py \
      --results-dir "$RESULTS"
    ;;
  *)
    echo "STAGE must be 12 or 16, got: $STAGE" >&2
    exit 1
    ;;
esac

echo "end=$(date -Is)"
