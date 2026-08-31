#!/bin/bash
#SBATCH --job-name=mp_prepare
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
N_SHARDS="${N_SHARDS:-24}"
cd "$REPO"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli prepare-shards \
    --output-root "$OUTPUT_ROOT" --n-shards "$N_SHARDS"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli make-decoy \
    --output-root "$OUTPUT_ROOT" --n-shards "$N_SHARDS" --seed 42
