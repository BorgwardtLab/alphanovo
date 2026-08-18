#!/bin/bash
# E2 — IMGT germline/SHM partition + per-stratum repertoire null, one array task per
# AlphaNovo model variant so all four run concurrently. Heavy: holds the ~5.5 GB pools
# and forks parallel null workers, so it requests a big-memory slice of the node.
#SBATCH --job-name=pbcr_imgt
#SBATCH --partition=p.hpcl94c
#SBATCH --array=0-3
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/imgt_%A_%a.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/imgt_%A_%a.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
VARIANTS=(peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
# 384-core / 2.3 TB nodes. Each draw copies a pool into a private buffer (clean memcpy),
# shuffles + scans it; the scan is memory-bandwidth bound so workers past ~24 mostly
# contend. 24 workers x ~1.5 GB transient + ~28 GB parent (pools + int32 index) fits
# easily; 2 jobs/node stays well under 300 GB.
WORKERS=24

cd "$REPO"
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_POOL_DIR=$OUT/pools_fulldepth
export PLASMA_BCR_IGBLAST_DIR=$OUT/igblast_fulldepth
export PLASMA_BCR_RESULTS_DIR=$OUT/results_fulldepth_$V
echo "variant=$V host=$(hostname) cpus=$SLURM_CPUS_PER_TASK workers=$WORKERS start=$(date -Is)"

uv run python experiments/plasma/bcr/16_imgt_partition.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --n-shuffles 200 --workers "$WORKERS"

echo "done variant=$V $(date -Is)"
