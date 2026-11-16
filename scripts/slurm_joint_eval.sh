#!/usr/bin/env bash
# Per-file evaluation of a joint bidirectional checkpoint.
#
# greedy uses n_beams=1 and returns one sequence; constrained uses the beam search
# defaults of config/inference.yaml. min_intensity=0.0 also comes from
# config/inference.yaml and is asserted by evaluate_per_file.py.
#
# evaluate_per_file.py counts the best fused candidate per spectrum.
#
# Usage:
#   sbatch scripts/slurm_joint_eval.sh \
#     <checkpoint> <peak-dir> <out-dir> <tag> [dataset-type] [decode]
#
# Environment (all optional):
#   SCRATCH_ROOT            Scratch base for uv state (default /dais/fs/scratch/$USER).
#   UV_PROJECT_ENVIRONMENT  Where uv materializes the project venv
#                           (default $SCRATCH_ROOT/venvs/alphanovo; created/synced by uv).
#   UV_CACHE_DIR            uv package cache (default $SCRATCH_ROOT/uv-cache).
#SBATCH --job-name=joint-eval
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH --output logs/slurm_logs/%j_%x.out
#SBATCH --error logs/slurm_logs/%j_%x.err

set -euo pipefail

if (( $# < 4 || $# > 6 )); then
  echo "usage: sbatch $0 <checkpoint> <peak-dir> <out-dir> <tag> [dataset-type] [decode]" >&2
  exit 2
fi

CKPT="$1"
PEAK_DIR="$2"
OUT="$3"
TAG="$4"
DATASET_TYPE="${5:-in_memory}"
DECODE="${6:-greedy}"

if [ "$DECODE" = "greedy" ]; then
  DECODE_OVERRIDES=(--override model.prediction_method=greedy --override model.n_beams=1 --override model.num_return_sequences=1)
elif [ "$DECODE" = "constrained" ]; then
  DECODE_OVERRIDES=(--override model.prediction_method=constrained)
else
  echo "decode must be greedy or constrained, got: $DECODE" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

export OMP_NUM_THREADS=1
SCRATCH_ROOT="${SCRATCH_ROOT:-/dais/fs/scratch/${USER}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_ROOT}/uv-cache}"
# Keep the venv on scratch, not in the repo checkout; uv creates and syncs it.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${SCRATCH_ROOT}/venvs/alphanovo}"
mkdir -p "$OUT"

nvidia-smi --query-gpu=name --format=csv,noheader || true
echo "[$(date -Is)] joint eval | ckpt=$(basename "$CKPT") peaks=$PEAK_DIR tag=$TAG type=$DATASET_TYPE"

srun uv run python scripts/evaluate_per_file.py \
  --checkpoint "$CKPT" \
  --peak-dir "$PEAK_DIR" \
  --output-csv "$OUT/metrics_${TAG}.csv" \
  --predictions-dir "$OUT/predictions_${TAG}" \
  "${DECODE_OVERRIDES[@]}" \
  --override "data.dataset_type=$DATASET_TYPE"

echo "[$(date -Is)] done"
