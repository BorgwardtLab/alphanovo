#!/bin/bash -l
#SBATCH --job-name=mp_depth2_screen_merge
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

# Joins the shards of 25_depth2_screen.sbatch into the screen table that build-fasta and
# per-run apply. Fails if a shard is missing, if the shards do not cover exactly the
# appended entries, or if any entry reaches the basis within one substitution.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
SPACE="${SPACE:-uhgp90}"
SHARDS="${SHARDS:?set SHARDS to the array size 25_depth2_screen.sbatch ran with}"

cd "$REPO"
uv run --no-sync python -m experiments.metaproteomics_explorations.dda_verification merge-depth2-screen \
  --space "$SPACE" --output-root "$OUTPUT_ROOT" --shards "$SHARDS"
