#!/bin/bash
#SBATCH --job-name=mp_abmap
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%A_%a.log
# Anchor-bag rescue over one arm, one single-core task per catalogue shard.
# CPU-only, and it belongs on the CPU partition. Do not name p.hpcl93 here: SLURM picks the
# partition offering the earliest start with no regard for list order, so a comma list sends
# the whole array to whichever GPU partition happens to be idle. Reach for p.hpcl93 only as
# explicit backfill when p.hpcl94c is congested: sbatch --partition=p.hpcl93 ...
#
# ARM selects the catalogue: the target arm is the real UHGP-90 partition, the decoy arm the
# composition-preserving shuffled one, which is size-matched by construction and is what
# bounds coincidental pattern matches. Both arms must cover the same shards and the same
# pattern file for their difference to mean anything.
# 00_submit_chain.sh derives the array range from N_SHARDS and applies a bounded
# BAG_ARRAY_CONCURRENCY cap when it submits this worker.
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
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

uv run --no-sync python -m experiments.metaproteomics_explorations.anchor_bag_map search \
    "$OUTPUT_ROOT/reference/shards/$SHARD_DIR/${SHARD_DIR}_${SHARD_ID}.faa" \
    "$PATTERNS" \
    "$AB/hits/${TAG}_shard_${SHARD_ID}.tsv"
