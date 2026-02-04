#!/bin/bash
#SBATCH --job-name=ms2pip_merge
#SBATCH --partition=p.hpcl8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark/jobs/ms2pip/logs/ms2pip_merge_%j.out
#SBATCH --error=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark/jobs/ms2pip/logs/ms2pip_merge_%j.err
#SBATCH --dependency=afterok:2102974:2102975:2102976:2102977:2102978:2102979:2102980:2102981:2102982:2102983:2102984:2102985:2102986:2102987:2102988:2102989:2102990:2102991:2102992:2102993:2102994:2102995:2102996:2102997

set -e

echo "Starting MS2PIP merge"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "Merging 24 files..."

cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark

# Ensure dependencies are installed
uv sync --quiet

uv run python 03_winnow_scoring/run_ms2pip_scoring.py merge \
    --output-dir /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/ms2pip_scored

echo "Merge completed"
echo "Date: $(date)"
