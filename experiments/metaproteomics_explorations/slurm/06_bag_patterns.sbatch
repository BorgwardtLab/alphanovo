#!/bin/bash
#SBATCH --job-name=mp_bag_patterns
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log
# Build the no-floor residual pattern population shared by both sweep arms. It reads the
# prediction CSVs directly, applies score and length cuts, and subtracts exact hits.
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
cd "$REPO"

uv run --no-sync python experiments/metaproteomics_explorations/anchor_bag_map.py patterns \
    --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR"
