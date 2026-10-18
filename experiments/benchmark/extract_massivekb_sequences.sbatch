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

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO_ROOT/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
SOURCE_DIR=/fs/pool/pool-mann-borgwardt/alphanovo/massive/training
OUTPUT_PATH="${OUTPUT_PATH:-${BENCHMARK_SUITE_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}/exclusions/training_sequences_massive.txt}"

cd "$REPO_ROOT"
uv run python -m experiments.benchmark.deleak_v2 extract-massivekb "$SOURCE_DIR" "$OUTPUT_PATH"
