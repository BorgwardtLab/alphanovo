#!/bin/bash
#SBATCH --job-name=mp_match_rust
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
THREADS="${THREADS:-$SLURM_CPUS_PER_TASK}"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.cli match-rust \
    --output-root "$OUTPUT_ROOT" \
    --predictions-dir "$PREDICTIONS_DIR" \
    --min-score 0.9 --min-length 9 --threads "$THREADS"
