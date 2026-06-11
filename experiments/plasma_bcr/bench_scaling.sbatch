#!/bin/bash
# Scaling benchmark: measures per-operation cost on reduced inputs and extrapolates to
# the full run, so runtime estimates are measured, not guessed. Exclusive node for clean
# timing. All output logged (loguru -> .err) + measurements TSV.
#SBATCH --job-name=pbcr_scale
#SBATCH --partition=p.hpcl94c
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/scale_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/scale_%j.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
cd "$REPO"
export PYTHONUNBUFFERED=1
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_POOL_DIR=$OUT/pools_fulldepth
export PLASMA_BCR_RESULTS_DIR=$OUT/results_fulldepth_peptdeep_2pp
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"

uv run python experiments/plasma_bcr/bench_scaling.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --min-len 9 --eff-parallel 8

echo "done=$(date -Is)"
