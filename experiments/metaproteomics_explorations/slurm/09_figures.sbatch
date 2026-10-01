#!/bin/bash
#SBATCH --job-name=mp_figures
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"

cd "$REPO"
uv run --no-sync python -m experiments.metaproteomics_explorations.figures \
    --output-root "$OUTPUT_ROOT"
