#!/bin/bash
#SBATCH --job-name=logo_comparison
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_logs/logo_comparison_%j.out
#SBATCH --error=logs/slurm_logs/logo_comparison_%j.err

set -euo pipefail

cd "$(git -C "${SLURM_SUBMIT_DIR:-.}" rev-parse --show-toplevel)"

uv run python experiments/hla/run_comparison.py \
    --percentile "${PERCENTILE:-95}" \
    --bootstrap "${BOOTSTRAP:-1000}"
