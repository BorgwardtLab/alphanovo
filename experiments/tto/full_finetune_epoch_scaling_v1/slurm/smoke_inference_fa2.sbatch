#!/usr/bin/bash
#SBATCH --job-name=tto-fa2-smoke
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%j_fa2_smoke.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
MANIFEST=$BATCH_ROOT/manifest.yaml
FA2_PYTHON=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/.venv/bin/python
SMOKE_ROOT=$OUTPUT_ROOT/fa2_smoke/$SLURM_JOB_ID

cd "$WORKTREE"
PEAK_PATH=$(uv run --no-sync python -c \
  'from pathlib import Path; from alphanovo.tto.batch import load_batch_manifest; import sys; manifest=load_batch_manifest(Path(sys.argv[1])); print(next(item.source_hdf for item in manifest.injections if item.name == "C12"))' \
  "$MANIFEST")
CHECKPOINT_PATH=$(uv run --no-sync python -c \
  'from pathlib import Path; from alphanovo.tto.batch import load_batch_manifest; import sys; print(load_batch_manifest(Path(sys.argv[1])).checkpoint)' \
  "$MANIFEST")
test -s "$CHECKPOINT_PATH"
mkdir -p "$SMOKE_ROOT"

unset SLURM_NTASKS
unset SLURM_PROCID
unset SLURM_LOCALID
unset SLURM_NODEID
unset SLURM_JOB_ID
unset SLURM_STEP_ID

PYTHONPATH="$WORKTREE${PYTHONPATH:+:$PYTHONPATH}" "$FA2_PYTHON" scripts/inference.py \
  debug=debug \
  inference.model.checkpoint="$CHECKPOINT_PATH" \
  inference.peak_path="$PEAK_PATH" \
  inference.output_path="$SMOKE_ROOT" \
  data.dataset_type=in_memory \
  compute.accelerator=gpu \
  compute.devices=2 \
  compute.num_nodes=1 \
  compute.n_workers=4 \
  model.varlen=true \
  training.multi_objective.enabled=true \
  logs.path="$SMOKE_ROOT/logs" \
  logs.csv.enable=false \
  logs.tb.enable=false \
  logs.wandb.enable=false \
  logs.comet.enable=false
