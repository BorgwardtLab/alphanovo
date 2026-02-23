#!/bin/bash
#SBATCH --job-name=ms2pip_10
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark/jobs/ms2pip/logs/ms2pip_10_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark/jobs/ms2pip/logs/ms2pip_10_%j.err

set -e

echo "Starting MS2PIP scoring for file 10"
echo "Hostname: $(hostname)"
echo "Date: $(date)"

cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark

# Ensure dependencies are installed
uv sync --quiet

uv run python 03_winnow_scoring/run_ms2pip_scoring.py process \
    --predictions-dir /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/predictions_winnow_no_penalty \
    --hdf-dir /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/hdf \
    --output-dir /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/ms2pip_scored_no_penalty \
    --file-idx 10 \
    --model Immuno-HCD

echo "Completed file 10"
echo "Date: $(date)"
