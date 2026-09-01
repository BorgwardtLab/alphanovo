#!/bin/bash
#SBATCH --job-name=mp_download
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
cd "$REPO"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli download \
    --output-root "$OUTPUT_ROOT"
