#!/bin/bash
#SBATCH --job-name=kaleidoscope-certify
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=logs/kaleidoscope_certify_%A_%a.out
#SBATCH --error=logs/kaleidoscope_certify_%A_%a.err

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with --array=1-N}"
: "${MANIFEST:?set MANIFEST to source_csv, spectrum_hdf, out_dir TSV columns}"

row_number=$((SLURM_ARRAY_TASK_ID + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for array task ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
IFS=$'\t' read -r SOURCE_CSV SPECTRUM_HDF OUT_DIR <<< "$row"

uv run python experiments/kaleidoscope/certify_predictions.py \
  --source-csv "$SOURCE_CSV" \
  --spectrum-hdf "$SPECTRUM_HDF" \
  --out-dir "$OUT_DIR"
