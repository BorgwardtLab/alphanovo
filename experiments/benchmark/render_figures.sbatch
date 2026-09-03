#!/bin/bash
#SBATCH --job-name=bench-figs
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=80
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/bench_figs_%j.out

# Re-render every benchmark figure and rebuild the compositing bundle. Run from the repo root:
#   sbatch experiments/benchmark/render_figures.sbatch
#
# The catalog and the precision curves share no mutable state, so `figures all` runs them at once
# and the wall time is the slower of the pair rather than their sum. The catalog is allowed 64
# panel workers while the concurrent curve pipeline uses at most twelve per-model workers.
# Eighty CPUs cover both parents and those pools without allocating CPUs the render cannot use.
#
# SLURM measured 4.8 GB peak RSS cold and 3.0 GB warm. 16 GB leaves >3x cold-run headroom
# while staying honest about this being a CPU-bound workload.
set -euo pipefail

SUITE="${BENCH_SUITE:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"

# The bootstrap band is a pure function of (rows, grid, denominators, derived seed) and costs 62% of
# a curve render, so it is cached on disk and keyed by a digest of those inputs and the current
# implementation. Both pipelines read and write it concurrently; writes go through an atomic rename,
# so a reader sees either the old entry or the new one, never a half-written band.
export BENCHMARK_PR_BAND_CACHE="${BENCHMARK_PR_BAND_CACHE:-$SUITE/bootstrap/cache/pr_bands}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$BENCHMARK_PR_BAND_CACHE" logs

echo "=== suite $SUITE"
echo "=== band cache $BENCHMARK_PR_BAND_CACHE"

/usr/bin/time -f '=== figures all: %e s wall, %M kB peak RSS' \
  uv run python -m experiments.benchmark.figures all \
    --figure-dir "$SUITE/report/figures" \
    --curve-dir "$SUITE/report/figures/precision-curves" \
    --bootstrap-root "$SUITE/bootstrap/results/spectrum" \
    --pooled-regime-root "$SUITE/bootstrap/results/regime" \
    --supplementary-dir outputs/supplementary_figures \
    --workers 64

# Strictly after the panels: the bundle links whatever `report/figures` now holds, and a bundle
# built from a half-written directory is the failure mode this ordering exists to prevent.
uv run python -m experiments.benchmark.compositing_bundle --runtag "$(basename "$SUITE" | sed 's/^suite_//')"
