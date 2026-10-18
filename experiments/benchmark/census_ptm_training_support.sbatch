#!/bin/bash
#SBATCH --partition=small
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=census_%j.out
#SBATCH --error=census_%j.err

set -euo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
WORK_ROOT="${WORK_ROOT:-$REPO/outputs/ptm_training_census}"
TRAINING_DIR="${TRAINING_DIR:?set TRAINING_DIR to the benchmark training corpus}"
SCRIPT=${SCRIPT:-$REPO/experiments/benchmark/census_ptm_training_support.py}
MANIFEST=${MANIFEST:-$WORK_ROOT/manifest.csv}
METADATA=${METADATA:-$WORK_ROOT/metadata.json}
OUTPUT=${OUTPUT:-$WORK_ROOT/ptm_training_support.csv}

uv run "$SCRIPT" "$TRAINING_DIR" "$MANIFEST" "$METADATA" "$OUTPUT"
