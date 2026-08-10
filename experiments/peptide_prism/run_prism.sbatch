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
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -euo pipefail
: "${MANIFEST:?set MANIFEST to a convert-cohort manifest.tsv}"
: "${PRISM_CAT:?set PRISM_CAT to the cohort -cat string}"
REPO="${PRISM_REPO_ROOT:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/peptide_prism}"
PRISM_OUTPUT="${PRISM_OUTPUT:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism}"
PRISM_LOG_DIR="${PRISM_LOG_DIR:-$PRISM_OUTPUT/logs}"
mkdir -p "$PRISM_LOG_DIR"
# SBATCH directives do not expand environment variables, so redirect after startup.
exec >"$PRISM_LOG_DIR/prism_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" \
  2>"$PRISM_LOG_DIR/prism_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
# The header occupies row 1, so array task 0 reads data row 2.
row=$((SLURM_ARRAY_TASK_ID + 2))
peaks=$(sed -n "${row}p" "$MANIFEST" | cut -f3)
[ -n "$peaks" ] || { echo "no peaks_csv at manifest row $row" >&2; exit 1; }
# PRISM_OUT_TAG keeps independent runs (ref-only vs WGS -var, smoke vs full) in
# separate output dirs so they do not clobber each other.
out="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-}"
export PRISM_XMX="${PRISM_XMX:-60G}"
bash "$REPO/experiments/peptide_prism/run_prism.sh" "$peaks" "$out" "$PRISM_CAT" \
  -nthreads "$SLURM_CPUS_PER_TASK" ${PRISM_EXTRA:-}
