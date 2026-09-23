#!/bin/bash
#SBATCH --job-name=rnova_finalize
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovafinal_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovafinal_%A_%a.err
#
# Submit this wrapper with the same array indices as the shard arrays and an
# afterok dependency naming EVERY shard-array job ID:
#   sbatch --dependency=afterok:<shard0_jobid>:<shard1_jobid> \
#     --array=0-N rnova_finalize.sbatch <manifest> [chunk_size]
# A finalizer without the machine-readable shard marker fails before it can
# publish anything. It invokes the unchanged resumable command contract in
# unsharded mode, which checks every shared chunk before concat.
set -euo pipefail
export UV_NO_SYNC=1
export PATH=/fs/home/hartout/.pixi/bin:$PATH

REPO="${RNOVA_REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
BENCH="${RNOVA_BENCH:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"
RESUME_RUNNER="${RNOVA_RESUME_RUNNER:-$REPO/experiments/benchmark/rnova_resumable.sbatch}"
MANIFEST="${1:?usage: sbatch ... rnova_finalize.sbatch <manifest> [chunk_size]}"
CHUNK_SIZE="${2:-100000}"

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
cell="${line%%|*}"
sp="${line##*|}"
[ -n "$cell" ] && [ -n "$sp" ] && [ "$cell" != "$line" ] \
  || { echo "FATAL: bad manifest line $SLURM_ARRAY_TASK_ID: '$line'" >&2; exit 1; }

CHUNK_DIR="$BENCH/predictions/RNoVA/.chunks/$cell/$sp"
FINALIZATION_MARKER="$CHUNK_DIR/.needs-finalize"
OUT="$BENCH/predictions/RNoVA/$cell/$sp.csv"

cd "$REPO"
uv run --offline --frozen python -m experiments.benchmark.rnova_chunk \
  require-finalization "$FINALIZATION_MARKER" "$cell" "$sp" \
  || { echo "FATAL: $cell/$sp has no valid needs-finalization state" >&2; exit 1; }

unset RNOVA_CHUNK_SHARD_COUNT RNOVA_CHUNK_SHARD_INDEX
export RNOVA_CHUNK_SHARD_COUNT=1
export RNOVA_CHUNK_SHARD_INDEX=0
export RNOVA_SEQFILL_PROCS=1
bash "$RESUME_RUNNER" "$MANIFEST" "$CHUNK_SIZE"

[ -s "$OUT" ] && [ -s "${OUT}.manifest.json" ] \
  || { echo "FATAL: finalizer returned without a final prediction + manifest for $cell/$sp" >&2; exit 1; }
rm -f "$FINALIZATION_MARKER"
echo "ok $cell/$sp finalized; cleared $FINALIZATION_MARKER"
