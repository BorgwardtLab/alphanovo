#!/usr/bin/env bash
#SBATCH --job-name=plasma-ncbi-number
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:h100_pcie_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%4
#SBATCH --output=output/ncbi_coverage/logs/number-%A_%a.log

set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

uv run --no-sync python experiments/plasma/scripts/05_ig_annotation/number_ncbi.py \
    --input-dir "output/ncbi_coverage/shards/$SLURM_ARRAY_TASK_ID" \
    --sequence-batch-size 2048 \
    --batch-size 256 \
    --ncpu "$SLURM_CPUS_PER_TASK"
