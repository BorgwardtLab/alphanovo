#!/bin/bash
#SBATCH --job-name=winnow_calibration
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/winnow_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/logs/winnow_%j.err
#SBATCH --partition=p.hpcl8,p.hpcl91
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Winnow calibration job for both InstaNovo and search engine predictions
# This uses the public Koina server for Prosit features

set -e

# Setup
WORKDIR="/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark"
EXPERIMENT_DIR="$WORKDIR/experiments/new_benchmark"
DATA_DIR="$WORKDIR/data/monodelphis"
VENV="$EXPERIMENT_DIR/.venv/bin"

cd "$EXPERIMENT_DIR"

echo "=== Winnow Calibration Job ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo ""

# Create output directories
mkdir -p "$DATA_DIR/logs"
mkdir -p "$DATA_DIR/winnow_results/instanovo_calibrated"
mkdir -p "$DATA_DIR/winnow_results/search_engine_calibrated"

# ============================================
# 1. Process InstaNovo predictions (368K spectra)
# ============================================
echo "=== Processing InstaNovo predictions ==="

INSTANOVO_PREDS="$DATA_DIR/winnow_prepared/prosit_filtered/predictions_prosit_compatible.csv"
INSTANOVO_SPECTRA="$DATA_DIR/winnow_prepared/prosit_filtered/spectra_prosit_compatible.parquet"
INSTANOVO_OUTPUT="$DATA_DIR/winnow_results/instanovo_calibrated/calibrated_results.csv"

if [ -f "$INSTANOVO_PREDS" ]; then
    echo "Running calibration on InstaNovo predictions..."
    echo "  Predictions: $INSTANOVO_PREDS"
    echo "  Spectra: $INSTANOVO_SPECTRA"
    echo "  Output: $INSTANOVO_OUTPUT"

    "$VENV/python" "$EXPERIMENT_DIR/winnow_calibrate_only.py" \
        --predictions "$INSTANOVO_PREDS" \
        --spectra "$INSTANOVO_SPECTRA" \
        --output "$INSTANOVO_OUTPUT"

    echo "InstaNovo calibration complete."
else
    echo "ERROR: InstaNovo filtered predictions not found at $INSTANOVO_PREDS"
fi

echo ""

# ============================================
# 2. Process search engine predictions (55K spectra)
# ============================================
echo "=== Processing search engine predictions ==="

SE_PREDS="$DATA_DIR/winnow_prepared/search_engine_filtered/predictions_prosit_compatible.csv"
SE_SPECTRA="$DATA_DIR/winnow_prepared/search_engine_filtered/spectra_prosit_compatible.parquet"
SE_OUTPUT="$DATA_DIR/winnow_results/search_engine_calibrated/calibrated_results.csv"

if [ -f "$SE_PREDS" ]; then
    echo "Running calibration on search engine predictions..."
    echo "  Predictions: $SE_PREDS"
    echo "  Spectra: $SE_SPECTRA"
    echo "  Output: $SE_OUTPUT"

    "$VENV/python" "$EXPERIMENT_DIR/winnow_calibrate_only.py" \
        --predictions "$SE_PREDS" \
        --spectra "$SE_SPECTRA" \
        --output "$SE_OUTPUT"

    echo "Search engine calibration complete."
else
    echo "ERROR: Search engine filtered predictions not found at $SE_PREDS"
fi

echo ""

# ============================================
# 3. Also run FDR estimation on search engine results
# ============================================
echo "=== Running FDR estimation on search engine results ==="

SE_FDR_OUTPUT="$DATA_DIR/winnow_results/search_engine_calibrated/fdr_filtered_results.csv"
SE_CONFIG="$DATA_DIR/winnow_results/search_engine_calibrated/dataset_config.yaml"

# Create config file
cat > "$SE_CONFIG" << EOF
beam_predictions_path: $SE_PREDS
spectrum_path: $SE_SPECTRA
EOF

MODEL_DIR="$("$VENV/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='InstaDeepAI/winnow-general-model'))")"

echo "Running winnow predict with 1% FDR threshold..."
"$VENV/winnow" predict \
    --data-source instanovo \
    --dataset-config-path "$SE_CONFIG" \
    --model-folder "$MODEL_DIR" \
    --method winnow \
    --fdr-threshold 0.01 \
    --confidence-column instanovo_prediction_log_probability \
    --output-path "$SE_FDR_OUTPUT" || echo "FDR estimation may have failed (expected if min FDR > 1%)"

echo ""
echo "=== Job Complete ==="
echo "End time: $(date)"
