#!/bin/bash
#SBATCH --job-name=predict_synthetic_l40s
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-31
#SBATCH --output=logs/inference_l40s_%a.log

CHECKPOINT="/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt"
BASE="/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic/inference_synthetic"
FILE_INDEX=$((SLURM_ARRAY_TASK_ID + 18))

uv run python scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.peak_path="$BASE/flat_input" \
  inference.output_path="$BASE/output" \
  inference.compute_metrics=true \
  inference.save_speclib=true \
  inference.file_index="$FILE_INDEX" \
  model.dim_model=512 \
  logs=inference \
  loaders=l40
