#!/bin/bash
#SBATCH --job-name=logo_comparison
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logo_comparison_%j.out
#SBATCH --error=logo_comparison_%j.err

cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/logo_plot_pipeline

.venv/bin/python experiments/logo/run_comparison.py \
    --percentile "${PERCENTILE:-95}" \
    --bootstrap "${BOOTSTRAP:-1000}"
