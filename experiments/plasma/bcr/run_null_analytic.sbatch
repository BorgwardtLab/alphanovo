#!/bin/bash
# Analytical repertoire null (E1 full candidate set + E2 per-stratum retained), one
# array task per AlphaNovo model variant. Replaces the shuffle-and-scan permutation
# null: validated to reproduce the permutation mean (99.4 vs 96.29) but computes
# p < 1e-5 in minutes instead of hours. All progress is logged (loguru -> .err), so a
# stall/crash is visible. Light: one real repertoire scan + vectorised Bernoulli draws.
#SBATCH --job-name=pbcr_anull
#SBATCH --partition=p.hpcl94c
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/anull_%A_%a.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/anull_%A_%a.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
VARIANTS=(peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"
export PYTHONUNBUFFERED=1
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_POOL_DIR=$OUT/pools_fulldepth
export PLASMA_BCR_IGBLAST_DIR=$OUT/igblast_fulldepth
export PLASMA_BCR_RESULTS_DIR=$OUT/results_fulldepth_$V
echo "variant=$V host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"

# E2 germline/SHM strata (cheap; idempotent). --skip-null: the null is now analytic.
uv run python experiments/plasma/bcr/16_imgt_partition.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --skip-null

# Analytical E1 (full candidate set) + E2 (per-stratum retained) repertoire nulls.
uv run python experiments/plasma/bcr/20_null_analytic.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --min-len 9 --n-draws-e1 50000 --n-draws-strata 1000000

echo "done variant=$V $(date -Is)"
