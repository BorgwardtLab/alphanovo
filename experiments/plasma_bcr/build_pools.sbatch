#!/bin/bash
# Distributed build of the 18 pool artifacts, one sample per array task. Reads the
# full-depth AIRR (PLASMA_BCR_IGBLAST_DIR) and writes pool artifacts to
# PLASMA_BCR_POOL_DIR, which the analysis steps then share by mmap.
#SBATCH --job-name=pbcr_build_pools
#SBATCH --partition=p.hpcl94c
#SBATCH --array=1-18
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=02:00:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/build_pool_S%a_%A.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/build_pool_S%a_%A.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PLASMA_BCR_POOL_DIR="$OUT/pools_fulldepth"

cd "$REPO"
echo "host=$(hostname) sample=S${SLURM_ARRAY_TASK_ID} start=$(date -Is) pool_dir=$PLASMA_BCR_POOL_DIR"
uv run python experiments/plasma_bcr/build_pools.py --sample "${SLURM_ARRAY_TASK_ID}"
echo "done sample=S${SLURM_ARRAY_TASK_ID} end=$(date -Is)"
