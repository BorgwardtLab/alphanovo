#!/bin/bash
# Materialize the per-modification benchmark cell from the v0.8.3 PTM holdout, then verify it.
#
# CPU-only and I/O-bound: it reads ~2 GB of Arrow, fans 496,200 PSMs into ~88 strata, and writes an
# Arrow shard, an HDF and an MGF per stratum plus a sha256 for each. Peak memory is bounded by the
# per-stratum cap rather than the corpus — `arrow_to_hdf` materializes one stratum at a time — so
# the source table plus one 5,000-row stratum is the working set, not 88 of them.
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

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
SOURCE=${SOURCE:-/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8.3_ptm_eval/ptm_holdout_tokens_only}
OUTPUT=${OUTPUT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083}
CAP=${CAP:-5000}
MIN_PSMS=${MIN_PSMS:-200}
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
