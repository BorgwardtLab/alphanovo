#!/bin/bash
#SBATCH --job-name=massivekb-sequences
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/%j-%x.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/%j-%x.err

set -euo pipefail

REPO_ROOT=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
SOURCE_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/massive/training
OUTPUT_PATH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/exclusions/training_sequences_massive.txt

cd "$REPO_ROOT"
uv run python -m experiments.benchmark.deleak_v2 extract-massivekb "$SOURCE_DIR" "$OUTPUT_PATH"
