#!/bin/bash
#SBATCH --partition=small
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/dais/u/phih/ptm_training_census/census_%j.out
#SBATCH --error=/dais/u/phih/ptm_training_census/census_%j.err

set -euo pipefail

WORK_ROOT=${WORK_ROOT:-/dais/u/phih/ptm_training_census}
TRAINING_DIR=${TRAINING_DIR:-/dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_ptmsplit/train_peptdeep_bootstrap_5}
SCRIPT=${SCRIPT:-$WORK_ROOT/census_ptm_training_support.py}
MANIFEST=${MANIFEST:-$WORK_ROOT/manifest.csv}
METADATA=${METADATA:-$WORK_ROOT/metadata.json}
OUTPUT=${OUTPUT:-$WORK_ROOT/ptm_training_support.csv}

uv run "$SCRIPT" "$TRAINING_DIR" "$MANIFEST" "$METADATA" "$OUTPUT"
