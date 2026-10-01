#!/bin/bash
#SBATCH --job-name=mp_prepare
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
N_SHARDS="${N_SHARDS:-24}"
cd "$REPO"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli prepare-shards \
    --output-root "$OUTPUT_ROOT" --n-shards "$N_SHARDS"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli make-decoy \
    --output-root "$OUTPUT_ROOT" --n-shards "$N_SHARDS" --seed 42
