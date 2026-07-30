#!/bin/bash
#SBATCH --job-name=kaleidoscope-vcf
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/kaleidoscope_prepare_%A_%a.out
#SBATCH --error=logs/kaleidoscope_prepare_%A_%a.err

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with --array=1-N%4}"
: "${MANIFEST:?set MANIFEST to variant_sample, somatic_vcf, germline_candidate_vcf, output_vcf, summary_json TSV columns}"
: "${REF_FASTA:?set REF_FASTA to the reference genome FASTA}"

row_number=$((SLURM_ARRAY_TASK_ID + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for array task ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
IFS=$'\t' read -r SAMPLE SOMATIC GERMLINE OUTPUT SUMMARY <<< "$row"
if [[ -z "$SAMPLE" || -z "$SOMATIC" || "$SOMATIC" == "-" || -z "$OUTPUT" || -z "$SUMMARY" ]]; then
  echo "Manifest row ${SLURM_ARRAY_TASK_ID} is missing a required preparation field" >&2
  exit 1
fi
GERMLINE_ARGS=()
if [[ -n "$GERMLINE" && "$GERMLINE" != "-" ]]; then
  GERMLINE_ARGS=(--germline-vcf "$GERMLINE")
fi

uv run python experiments/kaleidoscope/prepare_combined_vcf.py \
  --sample "$SAMPLE" \
  --somatic-vcf "$SOMATIC" \
  "${GERMLINE_ARGS[@]}" \
  --ref-fasta "$REF_FASTA" \
  --out-vcf "$OUTPUT" \
  --summary-json "$SUMMARY"
