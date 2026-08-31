#!/bin/bash
#SBATCH --job-name=mp_download
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
cd "$REPO"

uv run --no-sync python -m experiments.metaproteomics_explorations.cli download \
    --output-root "$OUTPUT_ROOT"
