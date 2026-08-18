#!/bin/bash
# Exploratory public-clonotype-sharing sweep (model-independent; reads full-depth pools).
#SBATCH --job-name=clono_explore
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/clonotype_sharing_explore/explore_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/clonotype_sharing_explore/explore_%j.err
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
export PLASMA_BCR_POOL_DIR=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/pools_fulldepth
cd "$REPO"
echo "start=$(date -Is) host=$(hostname)"
uv run python experiments/plasma/bcr/clonotype_sharing_explore.py
echo "done=$(date -Is)"
