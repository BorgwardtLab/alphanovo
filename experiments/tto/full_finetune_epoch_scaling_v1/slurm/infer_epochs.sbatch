#!/usr/bin/bash
#SBATCH --job-name=tto-infer-epochs
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --array=0-31%8
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%A_%a_infer_epochs.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
MANIFEST=$BATCH_ROOT/manifest.yaml
FA2_PYTHON=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/.venv/bin/python
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
EPOCHS=(0.5 1 2 5)
CONDITION_INDEX=$((SLURM_ARRAY_TASK_ID / ${#EPOCHS[@]}))
EPOCH_INDEX=$((SLURM_ARRAY_TASK_ID % ${#EPOCHS[@]}))
HELD_OUT=${CONDITIONS[$CONDITION_INDEX]}
TARGET_EPOCHS=${EPOCHS[$EPOCH_INDEX]}
EPOCH_LABEL=${TARGET_EPOCHS/./p}
CHECKPOINT_DIR=$OUTPUT_ROOT/folds/held_out_$HELD_OUT/config_10_epoch_$EPOCH_LABEL
CHECKPOINT_PATH=$CHECKPOINT_DIR/model_state.ckpt

cd "$WORKTREE"
PEAK_PATH=$(uv run --no-sync python -c \
  'import sys; from pathlib import Path; from alphanovo.tto.batch import load_batch_manifest; manifest=load_batch_manifest(Path(sys.argv[1])); print(next(item.source_hdf for item in manifest.injections if item.name == sys.argv[2]))' \
  "$MANIFEST" "$HELD_OUT")
SOURCE_STEM=$(basename "$PEAK_PATH" .hdf)
test -s "$CHECKPOINT_PATH"

unset SLURM_NTASKS
unset SLURM_PROCID
unset SLURM_LOCALID
unset SLURM_NODEID
unset SLURM_JOB_ID
unset SLURM_STEP_ID

PYTHONPATH="$WORKTREE${PYTHONPATH:+:$PYTHONPATH}" "$FA2_PYTHON" scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT_PATH" \
  inference.peak_path="$PEAK_PATH" \
  inference.output_path="$CHECKPOINT_DIR" \
  data.dataset_type=in_memory \
  compute.accelerator=gpu \
  compute.devices=2 \
  compute.num_nodes=1 \
  compute.n_workers=8 \
  model.varlen=true \
  training.multi_objective.enabled=true \
  logs.path="$CHECKPOINT_DIR/inference_logs" \
  logs.csv.enable=false \
  logs.tb.enable=false \
  logs.wandb.enable=false \
  logs.comet.enable=false

test -s "$CHECKPOINT_DIR/$SOURCE_STEM.hdf"
test -s "$CHECKPOINT_DIR/${SOURCE_STEM}_predictions.csv"
uv run --no-sync python scripts/tto_batch.py finalize-full-finetune-epoch-inference \
  --output-dir "$CHECKPOINT_DIR" \
  --result-name "$SOURCE_STEM"
