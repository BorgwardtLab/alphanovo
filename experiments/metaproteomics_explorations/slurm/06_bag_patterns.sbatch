#!/bin/bash
#SBATCH --job-name=mp_bag_patterns
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log
# Extract the pattern file both arms of the anchor-bag sweep read. It has to sit between
# the exact merge and the fanout: the patterns are exactly the residual the exact pass left,
# so it is read out of peptide_matches.parquet, and every array task needs the file already
# written before it starts.
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
# The sweep is deliberately wide: no anchor-length pre-cut here. `fold-bags` applies the cut,
# so one sweep measures yield and entrapment at every threshold instead of at one.
cd "$REPO"

uv run --no-sync python experiments/metaproteomics_explorations/anchor_bag_map.py patterns \
    --output-root "$OUTPUT_ROOT"
