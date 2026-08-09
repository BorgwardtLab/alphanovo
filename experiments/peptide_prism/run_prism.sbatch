#!/bin/bash
# SLURM array over a convert-cohort manifest (TSV with a 'peaks_csv' last column),
# one Peptide-PRISM run per PEAKS CSV. Submit per cohort, e.g.:
#   MANIFEST=$PEAKS_DIR/a375_dia/manifest.tsv PRISM_CAT="$A375_CAT" \
#     PRISM_EXTRA="-maxlen 15 -var $OUT/a375.normalized.vcf" \
#     sbatch --array=0-15 experiments/peptide_prism/run_prism.sbatch
#   MANIFEST=$PEAKS_DIR/plasma_dda/manifest.tsv PRISM_CAT="$PLASMA_CAT" \
#     PRISM_EXTRA="-maxlen 25" sbatch --array=0-17 experiments/peptide_prism/run_prism.sbatch
# (Set --array to N-1 where N = data rows in the manifest.)
#SBATCH --job-name=prism
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/prism_%A_%a.err
set -euo pipefail
: "${MANIFEST:?set MANIFEST to a convert-cohort manifest.tsv}"
: "${PRISM_CAT:?set PRISM_CAT to the cohort -cat string}"
# The checkout to run from. Defaults to wherever sbatch was invoked, which is the repo
# root by convention; set PRISM_REPO to submit from elsewhere. Never hardcode a worktree
# path here -- the previous one was deleted and every task kept pointing at it.
REPO="${PRISM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -x "$REPO/experiments/peptide_prism/run_prism.sh" ] || {
  echo "no run_prism.sh under $REPO; set PRISM_REPO to the checkout" >&2; exit 1; }
mkdir -p /fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs
# manifest: header at row 1, data rows follow; array task 0 -> data row 2.
row=$((SLURM_ARRAY_TASK_ID + 2))
peaks=$(sed -n "${row}p" "$MANIFEST" | cut -f3)
[ -n "$peaks" ] || { echo "no peaks_csv at manifest row $row" >&2; exit 1; }
# PRISM_OUT_TAG keeps independent runs (ref-only vs WGS -var, smoke vs full) in
# separate output dirs so they do not clobber each other.
out="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-}"
export PRISM_XMX="${PRISM_XMX:-60G}"
bash "$REPO/experiments/peptide_prism/run_prism.sh" "$peaks" "$out" "$PRISM_CAT" \
  -nthreads "$SLURM_CPUS_PER_TASK" ${PRISM_EXTRA:-}
