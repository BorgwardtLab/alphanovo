#!/bin/bash
#SBATCH --job-name=download_winnow
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat_new_benchmark

uv run --with pridepy python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download-all
uv run --with pridepy python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download-splits
