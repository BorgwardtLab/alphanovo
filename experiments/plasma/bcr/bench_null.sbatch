#!/bin/bash
# Compute-node benchmark for the repertoire null: measure the true per-draw rate on a
# clean exclusive node at two worker counts (to see memory-bandwidth scaling) and
# confirm the null mean reproduces the permutation result (~96 for len>=9), before
# committing to a 1000-shuffle run. Pure-null timing comes from the "draws X/N |
# elapsed Ys" progress lines; the germline/pool-load overhead is separate.
#SBATCH --job-name=pbcr_bench
#SBATCH --partition=p.hpcl94c
#SBATCH --exclusive
#SBATCH --cpus-per-task=72
#SBATCH --mem=500G
#SBATCH --time=00:40:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/bench_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/bench_%j.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
cd "$REPO"
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_POOL_DIR=$OUT/pools_fulldepth
export PLASMA_BCR_IGBLAST_DIR=$OUT/igblast_fulldepth
export PLASMA_BCR_RESULTS_DIR=$OUT/results_fulldepth_peptdeep_2pp
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"

for W in 24 64; do
  echo "===== workers=$W (n_shuffles=48) ====="
  /usr/bin/time -v uv run python experiments/plasma/bcr/16_imgt_partition.py \
    --results-dir "$PLASMA_BCR_RESULTS_DIR" --n-shuffles 48 --workers "$W" \
    2>&1 | grep -E "Observed|owner-specific|draws [0-9]|Per-stratum|^ *all |Maximum resident" | tail -25
done
echo "done=$(date -Is)"
