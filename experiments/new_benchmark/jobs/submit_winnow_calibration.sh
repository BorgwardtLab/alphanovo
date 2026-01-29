#!/bin/bash
#SBATCH --job-name=winnow_calibration
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/winnow_calibration_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/winnow_calibration_%j.err
#SBATCH --partition=p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00

# Run Winnow calibration on AlphaNovo predictions
# Requires Koina server running (see run_koina_server.sh)

set -euo pipefail

echo "Starting Winnow calibration"
echo "Start time: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

# Check GPU
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "GPU info:"
    nvidia-smi --query-gpu=name,memory.total --format=csv
fi

# Paths
REPO_DIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark"
WINNOW_DIR="$REPO_DIR/data/monodelphis/winnow_prepared/prosit_filtered"
OUTPUT_DIR="$REPO_DIR/data/monodelphis/winnow_results"

PREDICTIONS="$WINNOW_DIR/predictions_prosit_compatible.csv"
SPECTRA="$WINNOW_DIR/spectra_prosit_compatible.parquet"
OUTPUT="$OUTPUT_DIR/calibrated_predictions.csv"

# Check Koina server
KOINA_HOST_FILE="$REPO_DIR/data/monodelphis/prosit/koina_host.txt"
if [ -f "$KOINA_HOST_FILE" ]; then
    KOINA_HOST=$(cat "$KOINA_HOST_FILE")
    echo ""
    echo "Using Koina server at: $KOINA_HOST:8500"
else
    echo "WARNING: Koina host file not found at $KOINA_HOST_FILE"
fi

echo ""
echo "Input predictions: $PREDICTIONS"
echo "Input spectra: $SPECTRA"
echo "Output: $OUTPUT"

# Verify inputs
if [ ! -f "$PREDICTIONS" ]; then
    echo "ERROR: Predictions file not found: $PREDICTIONS"
    exit 1
fi

if [ ! -f "$SPECTRA" ]; then
    echo "ERROR: Spectra file not found: $SPECTRA"
    exit 1
fi

echo ""
echo "Predictions file info:"
wc -l "$PREDICTIONS"
head -1 "$PREDICTIONS"

mkdir -p "$OUTPUT_DIR"

echo ""
echo "Running Winnow calibration..."
cd "$REPO_DIR/experiments/new_benchmark"

uv run python scripts/winnow_calibrate_only.py \
    --predictions "$PREDICTIONS" \
    --spectra "$SPECTRA" \
    --output "$OUTPUT"

echo ""
echo "Winnow calibration complete"
echo "Output file:"
if [ -f "$OUTPUT" ]; then
    ls -lh "$OUTPUT"
    wc -l "$OUTPUT"
fi

echo ""
echo "End time: $(date)"
