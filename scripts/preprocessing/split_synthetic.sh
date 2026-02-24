#!/bin/bash
#SBATCH --job-name=split_synthetic
#SBATCH --partition=p.hpcl94g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/split_synthetic_%j.out
#SBATCH --error=logs/split_synthetic_%j.err

set -euo pipefail

cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo
mkdir -p logs

echo "Starting synthetic data split on $(hostname) at $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"

uv run python scripts/preprocessing/split_synthetic_data.py \
    --input-dir /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic/all_files \
    --output-dir /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic \
    --val-fraction 0.1 \
    --max-val-samples 8192 \
    --n-workers 12 \
    --seed 3407

echo "Finished at $(date)"
