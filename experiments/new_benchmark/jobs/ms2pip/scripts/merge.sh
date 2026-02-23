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
#SBATCH --dependency=afterok:2113603:2113606:2113609:2113612:2113615:2113618:2113621:2113623:2113626:2113629:2113632:2113635:2113638:2113641:2113644:2113647:2113650:2113653:2113656:2113659:2113662:2113665:2113668:2113671

set -e

echo "Starting MS2PIP merge"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "Merging 24 files..."

cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/experiments/new_benchmark

# Ensure dependencies are installed
uv sync --quiet

uv run python 03_winnow_scoring/run_ms2pip_scoring.py merge \
    --output-dir /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark/data/monodelphis/ms2pip_scored_no_penalty

echo "Merge completed"
echo "Date: $(date)"
