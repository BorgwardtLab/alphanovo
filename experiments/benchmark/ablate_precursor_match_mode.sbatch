#!/bin/bash
# Predict one five-species species under a chosen precursor_match_mode.
#
# `inference.precursor_match_mode` is the single source for all three consumers: it reaches the
# model (constrained-decoding bounds and confidence penalties), the dataset (whether isolation
# windows are loaded at all) and the shared scorer when selected for scoring.
#
# Both modes read the same acquisition-only cohort. Window mode additionally requires measured
# isolation-window columns and fails without them.
#
# Submit at default nice so an ablation someone is waiting on outranks the bulk suite array, which
# runs at nice=10000:
#   MODE=window SPECIES=Monodelphis_domestica sbatch experiments/benchmark/ablate_precursor_match_mode.sbatch
#SBATCH --job-name=ablate_match
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ablate_%x_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ablate_%x_%j.err
set -euo pipefail

BENCH="${BENCHMARK_SUITE_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"
SOURCE_ROOT=$BENCH/src/alphanovo_jbd_3b9fc6a4f
CKPT=/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt

MODE=${MODE:?MODE must be ppm or window}
SPECIES=${SPECIES:?SPECIES must name a five-species cell species}
case "$MODE" in
  window|ppm) ;;
  *) echo "MODE must be ppm or window, got: $MODE" >&2; exit 64 ;;
esac
CELL_DIR="${ABLATION_CELL_ROOT:-$BENCH/curated/five_v083_deleaked_observed}"

HDF=$CELL_DIR/hdf/$SPECIES.hdf
OUT=$BENCH/ablation_precursor_match_mode/$MODE/$SPECIES
test -f "$HDF" || { echo "missing input HDF: $HDF" >&2; exit 66; }

echo "[$(date +%H:%M:%S)] $SPECIES mode=$MODE on $(hostname)"
echo "  hdf: $HDF"
echo "  out: $OUT"

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"
INPUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/alphanovo-ablation.XXXXXX")
trap 'rm -rf "$INPUT_DIR"' EXIT
INPUT_HDF="$INPUT_DIR/$(basename "$HDF")"
uv run --no-sync python -m experiments.benchmark.precursor_inputs stage "$HDF" "$INPUT_HDF"

cd "$SOURCE_ROOT"
uv run --offline --frozen --no-sync python scripts/inference.py \
  "hydra.run.dir=$OUT.hydra" \
  "inference.model.checkpoint=$CKPT" \
  "inference.peak_path=$INPUT_HDF" \
  "inference.output_path=$OUT" \
  "inference.precursor_match_mode=$MODE" \
  inference.save_speclib=false \
  inference.compute_metrics=false \
  preprocessing.min_sequence_coverage=0 \
  model.varlen=false \
  model.prediction_method=constrained \
  model.n_beams=10 \
  model.num_return_sequences=1 \
  data.dataset_type=in_memory \
  training.multi_objective.enabled=true \
  loaders.val_batch_size=32 \
  logs.wandb.enable=false \
  logs.comet.enable=false

echo "[$(date +%H:%M:%S)] done $SPECIES mode=$MODE"
