#!/bin/bash
# SLURM array over the two-column MPNST ``manifest.tsv`` written by
# ``alphanovo_to_peaks.py convert-cohort``. One task runs one PEAKS CSV.
#
# Set the array upper bound to one less than the number of manifest data rows:
#   MANIFEST=$PRISM_OUTPUT/peaks_csv/mpnst_holdout/manifest.tsv
#   sbatch --array=0-7 experiments/peptide_prism/run_prism.sbatch
# Adjust ``0-7`` if the manifest contains a different number of acquisitions.
#SBATCH --job-name=prism-mpnst
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_mpnst_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_mpnst_%A_%a.err
set -euo pipefail
: "${MANIFEST:?set MANIFEST to a convert-cohort manifest.tsv}"
# The checkout to run from. Defaults to wherever sbatch was invoked, which is the repo
# root by convention; set PRISM_REPO to submit from elsewhere. Never hardcode a worktree
# path here -- the previous one was deleted and every task kept pointing at it.
REPO="${PRISM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -x "$REPO/experiments/peptide_prism/run_prism.sh" ] || {
  echo "no run_prism.sh under $REPO; set PRISM_REPO to the checkout" >&2; exit 1; }
mkdir -p /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs
# manifest: header at row 1; task 0 reads data row 2. ``peaks_csv`` is column 2.
row=$((SLURM_ARRAY_TASK_ID + 2))
peaks=$(sed -n "${row}p" "$MANIFEST" | cut -f2)
[ -n "$peaks" ] || { echo "no peaks_csv at manifest row $row" >&2; exit 1; }
# PRISM_OUT_TAG separates a smoke run from the full MPNST output.
out="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-}"
export PRISM_XMX="${PRISM_XMX:-60G}"
extra=()
if [ -n "${PRISM_TEST:-}" ]; then extra=(-test); fi
bash "$REPO/experiments/peptide_prism/run_prism.sh" "$peaks" "$out" \
  -nthreads "$SLURM_CPUS_PER_TASK" "${extra[@]}"
