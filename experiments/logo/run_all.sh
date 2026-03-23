#!/usr/bin/env bash
set -euo pipefail

INPUT_FASTA="${1:?Usage: run_all.sh <input.fasta|input_dir> [output_dir] [min_score]}"
OUTPUT_DIR="${2:-output}"
MIN_SCORE="${3:-}"

mkdir -p "$OUTPUT_DIR"

PYTHON="${PYTHON:-python}"

# If input is a directory of CSVs, convert to FASTA first
if [ -d "$INPUT_FASTA" ]; then
    SCORE_FLAG=""
    if [ -n "$MIN_SCORE" ]; then
        SCORE_FLAG="--min-score $MIN_SCORE"
    fi
    $PYTHON experiments/logo/00_csv_to_fasta.py \
        --input-dir "$INPUT_FASTA" \
        --output "$OUTPUT_DIR/peptides.fasta" \
        $SCORE_FLAG
    INPUT_FASTA="$OUTPUT_DIR/peptides.fasta"
fi

$PYTHON experiments/logo/01_filter_9mers.py \
    --input "$INPUT_FASTA" \
    --output "$OUTPUT_DIR/filtered_9mers.tsv"

$PYTHON experiments/logo/02_predict_binding.py \
    --input "$OUTPUT_DIR/filtered_9mers.tsv" \
    --output "$OUTPUT_DIR/binding_predictions.tsv"

$PYTHON experiments/logo/03_plot_logos.py \
    --input "$OUTPUT_DIR/binding_predictions.tsv" \
    --output-dir "$OUTPUT_DIR/logos/"
