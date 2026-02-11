#!/bin/bash
#SBATCH --job-name=predict_synthetic_h100
#SBATCH --partition=p.hpcl91
#SBATCH --exclude=hpcl9101
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/inference_h100_%a.log

CHECKPOINT="/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt"
BASE="/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic/inference_synthetic"
FILE_INDEX=$((SLURM_ARRAY_TASK_ID + 6))

uv run python scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.peak_path="$BASE/flat_input" \
  inference.output_path="$BASE/output" \
  inference.compute_metrics=true \
  inference.save_speclib=true \
  inference.file_index="$FILE_INDEX" \
  model.dim_model=512 \
  logs=inference \
  loaders=h100
