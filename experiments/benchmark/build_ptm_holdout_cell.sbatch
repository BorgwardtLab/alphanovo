#!/bin/bash
# Materialize the per-modification benchmark cell from the v0.8.3 PTM holdout, then verify it.
#
# CPU-only and I/O-bound: each stratum emits Arrow, HDF and MGF data with path/count
# records. Memory is bounded by the source table and one materialized stratum.
#
# `verify` runs in the same job on purpose: an unverified cell is the input to ~990 downstream
# inference tasks, and finding a stratum whose MGF and HDF disagree after those have been submitted
# is far more expensive than finding it here.
#SBATCH --job-name=ptm_cell
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_cell_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ptm_cell_%j.err
set -euo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
SOURCE=${SOURCE:?set SOURCE to the acquisition-backfilled PTM holdout Arrow directory}
OUTPUT=${OUTPUT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_observed}
CAP=${CAP:-5000}
MIN_PSMS=${MIN_PSMS:-3}
SEED=${SEED:-42}

cd "$REPO"
echo "[$(date +%H:%M:%S)] source=$SOURCE output=$OUTPUT cap=$CAP min_psms=$MIN_PSMS seed=$SEED"

# An empty "${BUILD_ARGS:-}" would reach Typer as a literal empty argument and be rejected, so the
# extras go through an array that expands to nothing when unset.
read -r -a EXTRA_ARGS <<< "${BUILD_ARGS:-}"

uv run --frozen python -m experiments.benchmark.build_ptm_holdout_cell build \
  "$SOURCE" "$OUTPUT" --cap "$CAP" --min-psms "$MIN_PSMS" --seed "$SEED" "${EXTRA_ARGS[@]}"

echo "[$(date +%H:%M:%S)] build done; verifying"
uv run --frozen python -m experiments.benchmark.build_ptm_holdout_cell verify "$OUTPUT"
echo "[$(date +%H:%M:%S)] verified"
