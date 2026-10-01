#!/bin/bash -l
#SBATCH --job-name=mp_depth2_screen
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=3:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%A_%a.log
set -euo pipefail

# One shard of the depth-two mass-equivalent screen over the pooled appended entries of a
# search space. Every shard builds one Aho-Corasick automaton over its peptides' depth-two
# families (forward and reversed control) and streams the basis once, so the array's wall
# time is one pass over the basis and its memory is one shard's automaton. Submit with
# --array=0-$((SHARDS-1)) and the same SHARDS; merge with 26_depth2_screen_merge.sbatch.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
SPACE="${SPACE:-uhgp90}"
SHARDS="${SHARDS:?set SHARDS to the array size}"
: "${SLURM_ARRAY_TASK_ID:?submit with --array=0-$((SHARDS - 1))}"

cd "$REPO"
uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification screen-depth2 \
  --space "$SPACE" --output-root "$OUTPUT_ROOT" --shard "$SLURM_ARRAY_TASK_ID" --shards "$SHARDS"
