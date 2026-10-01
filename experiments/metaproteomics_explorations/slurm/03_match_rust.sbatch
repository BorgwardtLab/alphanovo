#!/bin/bash
#SBATCH --job-name=mp_match_rust
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
THREADS="${THREADS:-$SLURM_CPUS_PER_TASK}"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.cli match-rust \
    --output-root "$OUTPUT_ROOT" \
    --predictions-dir "$PREDICTIONS_DIR" \
    --min-score 0.9 --min-length 9 --threads "$THREADS"
