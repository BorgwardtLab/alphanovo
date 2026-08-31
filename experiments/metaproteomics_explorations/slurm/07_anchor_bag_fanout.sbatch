#!/bin/bash
#SBATCH --job-name=mp_abmap
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-23%24
#SBATCH --output=logs/%x_%A_%a.log
# Anchor-bag rescue over all 24 shards of one arm, one single-core task per shard.
# CPU-only, and it belongs on the CPU partition. Do not name p.hpcl93 here: SLURM picks the
# partition offering the earliest start with no regard for list order, so a comma list sends
# the whole array to whichever GPU partition happens to be idle. Reach for p.hpcl93 only as
# explicit backfill when p.hpcl94c is congested: sbatch --partition=p.hpcl93 ...
#
# ARM selects the catalogue: the target arm is the real UHGP-90 partition, the decoy arm the
# composition-preserving shuffled one, which is size-matched by construction and is what
# bounds coincidental pattern matches. Both arms must cover the same shards and the same
# pattern file for their difference to mean anything.
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
ARM="${ARM:-target}"
AB="$OUTPUT_ROOT/matches/anchor_bag"
PATTERNS="${PATTERNS:-$AB/patterns.txt}"
SHARD_ID=$(printf '%04d' "$SLURM_ARRAY_TASK_ID")
cd "$REPO"

case "$ARM" in
    target) SHARD_DIR=microbial;       TAG="${TAG:-bag}" ;;
    decoy)  SHARD_DIR=microbial_decoy; TAG="${TAG:-bag_decoy}" ;;
    *) echo "unknown ARM: $ARM (target|decoy)" >&2; exit 1 ;;
esac

uv run --no-sync python experiments/metaproteomics_explorations/anchor_bag_map.py search \
    "$OUTPUT_ROOT/reference/shards/$SHARD_DIR/${SHARD_DIR}_${SHARD_ID}.faa" \
    "$PATTERNS" \
    "$AB/hits/${TAG}_shard_${SHARD_ID}.tsv"
