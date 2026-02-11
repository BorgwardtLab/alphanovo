#!/bin/bash
#SBATCH --job-name=predict_synthetic_rtx5000
#SBATCH --partition=p.hpcl8
#SBATCH --gres=gpu:rtx5000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --array=0-17
#SBATCH --output=logs/inference_rtx5000_%a.log

CHECKPOINT="/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt"
BASE="/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic/inference_synthetic"
FILE_INDEX=$SLURM_ARRAY_TASK_ID

uv run python scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.peak_path="$BASE/flat_input" \
  inference.output_path="$BASE/output" \
  inference.compute_metrics=true \
  inference.save_speclib=true \
  inference.file_index="$FILE_INDEX" \
  model.dim_model=512 \
  logs=inference \
  loaders=rtx5000
