#!/bin/bash
#SBATCH --job-name=bench_aggregate
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/aggregate_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/aggregate_%j.err
set -euo pipefail
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:?submit from the repository root or set REPO_ROOT}}"
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
export BENCHMARK_HASH_CACHE="${BENCHMARK_HASH_CACHE:-$BENCH/cache/file_digests.sqlite}"
[ -f "$REPO/pyproject.toml" ] || { echo "invalid repository root: $REPO" >&2; exit 66; }
cd "$REPO"
uv run python -m experiments.benchmark.aggregate_suite --runtag 20260628 --no-aggregate-only
