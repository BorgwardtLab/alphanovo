#!/bin/bash
#SBATCH --job-name=logo_comparison
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logo_comparison_%j.out
#SBATCH --error=logo_comparison_%j.err

set -euo pipefail

cd "$(git -C "${SLURM_SUBMIT_DIR:-.}" rev-parse --show-toplevel)"

uv run python experiments/logo/run_comparison.py \
    --percentile "${PERCENTILE:-95}" \
    --bootstrap "${BOOTSTRAP:-1000}"
