#!/bin/bash
# Aggregate the suite and render the PTM-holdout supplementary panels.
#
# Split out from `ptm_holdout_finalize.sbatch` after that job's aggregate step proved unusable:
# `aggregate_suite --no-aggregate-only` refreshes a stale metrics artifact by calling
# `score_competitor`, which shells out to the `external_model_evals` CLI and computes the full
# 17-metric set. Measured 2026-08-21: four artifacts in 2.5 h, i.e. ~18 h for the ~15 pairs my
# models.yaml edit invalidated. `score_cell` does the same work restricted to
# `PUBLISHED_METRIC_NAMES` with one ground-truth parse per species, in 7-28 min per whole cell.
#
# So the competitor metrics must already be fresh when this runs. All that is left for
# `--no-aggregate-only` here is rebuilding the AlphaNovo per-cell CSVs, which only collates
# per-species artifacts and is fast.
#SBATCH --job-name=ptm_render
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_render_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_render_%j.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
export BENCHMARK_HASH_CACHE="${BENCHMARK_HASH_CACHE:-$BENCH/cache/file_digests.sqlite}"

cd "$REPO" || exit 1

echo "[$(date +%H:%M:%S)] aggregating"
uv run --frozen python -m experiments.benchmark.aggregate_suite --runtag 20260628 --no-aggregate-only || exit 1

echo "[$(date +%H:%M:%S)] rendering panels"
# Single-command Typer app: the command name collapses away, so pass options only, never `render`.
uv run --frozen python -m experiments.benchmark.ptm_holdout_panels \
  --out-dir "$REPO/outputs/supplementary_figures/ptm_holdout_v083" || exit 1

echo "[$(date +%H:%M:%S)] done"
ls -la "$REPO/outputs/supplementary_figures/ptm_holdout_v083"
