#!/bin/bash
#SBATCH --job-name=mp_figures
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# Taxonomy LCA loads matches/rust/microbial_hits.tsv whole. Against UHGP-100 (190M
# peptide-protein pairs) this measured a 97.5 GB peak RSS in 18 min, so 160G/2h keeps
# real headroom without asking for a share that queues behind everything on a busy node.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.figures \
    --output-root "$OUTPUT_ROOT"
