#!/bin/bash
# Paired plasma + WGS Prism run: one task per donor, each searching that donor's
# plasma de novo peptides against THEIR OWN normalized WGS VCF (-var). Reads a
# manifest_paired.tsv with columns: key, donor, wgs, peaks_csv, vcf (vcf empty ->
# reference-only, e.g. Ind4 whose WGS s04 is missing).
# Submit: MANIFEST=.../manifest_paired.tsv PRISM_CAT="$PLASMA_VAR_CAT" \
#           sbatch --array=0-17 run_prism_paired.sbatch
#SBATCH --job-name=prism_pair
#SBATCH --partition=p.hpcl94c,p.hpcl93
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
set -euo pipefail
: "${MANIFEST:?set MANIFEST to manifest_paired.tsv}"
: "${PRISM_CAT:?set PRISM_CAT}"
REPO="${PRISM_REPO_ROOT:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/peptide_prism}"
PRISM_OUTPUT="${PRISM_OUTPUT:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism}"
PRISM_LOG_DIR="${PRISM_LOG_DIR:-$PRISM_OUTPUT/logs}"
mkdir -p "$PRISM_LOG_DIR"
# SBATCH directives do not expand environment variables, so redirect after startup.
exec >"$PRISM_LOG_DIR/prismpair_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" \
  2>"$PRISM_LOG_DIR/prismpair_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err"
row=$((SLURM_ARRAY_TASK_ID + 2))
line=$(sed -n "${row}p" "$MANIFEST")
[ -n "$line" ] || { echo "no manifest row $row" >&2; exit 1; }
peaks=$(printf '%s' "$line" | cut -f4)
vcf=$(printf '%s' "$line" | cut -f5)
out="$(dirname "$peaks")/prism_out${PRISM_OUT_TAG:-_var}"
export PRISM_XMX="${PRISM_XMX:-90G}"
extra=(-maxlen 25 -nthreads "$SLURM_CPUS_PER_TASK")
if [ -n "$vcf" ] && [ -s "$vcf" ]; then
  extra+=(-var "$vcf")
  echo "donor row $row: -var $vcf"
else
  echo "donor row $row: reference-only (no WGS)"
fi
bash "$REPO/experiments/peptide_prism/run_prism.sh" "$peaks" "$out" "$PRISM_CAT" "${extra[@]}"
