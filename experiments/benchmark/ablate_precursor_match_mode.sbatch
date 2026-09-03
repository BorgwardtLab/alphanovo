#!/bin/bash
# Score one five-species species under a chosen precursor_match_mode.
#
# `inference.precursor_match_mode` is the single source for all three consumers: it reaches the
# model (constrained-decoding bounds and confidence penalties), the dataset (whether isolation
# windows are loaded at all) and the metrics. Overriding it alone is therefore a real ablation
# rather than a metric-only relabelling.
#
# window mode requires the three isolation-window columns per spectrum and fails loud without them,
# so it runs against the `_isowin` cell built by rawiso/backfill_five_species_cell.py. That cell is
# a byte copy of the published one plus the three columns, so both arms score the same spectra in
# the same order.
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

BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
SOURCE_ROOT=$BENCH/src/alphanovo_jbd_3b9fc6a4f
CKPT=/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt

MODE=${MODE:?MODE must be ppm or window}
SPECIES=${SPECIES:?SPECIES must name a five-species cell species}
case "$MODE" in
  window) CELL_DIR=$BENCH/curated/five_v083_deleaked_isowin ;;
  ppm)    CELL_DIR=$BENCH/curated/five_v083_deleaked ;;
  *) echo "MODE must be ppm or window, got: $MODE" >&2; exit 64 ;;
esac

HDF=$CELL_DIR/hdf/$SPECIES.hdf
OUT=$BENCH/ablation_precursor_match_mode/$MODE/$SPECIES
test -f "$HDF" || { echo "missing input HDF: $HDF" >&2; exit 66; }

echo "[$(date +%H:%M:%S)] $SPECIES mode=$MODE on $(hostname)"
echo "  hdf: $HDF"
echo "  out: $OUT"

cd "$SOURCE_ROOT"
uv run --offline --frozen python scripts/inference.py \
  "hydra.run.dir=$OUT.hydra" \
  "inference.model.checkpoint=$CKPT" \
  "inference.peak_path=$HDF" \
  "inference.output_path=$OUT" \
  "inference.precursor_match_mode=$MODE" \
  inference.save_speclib=false \
  inference.compute_metrics=true \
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
