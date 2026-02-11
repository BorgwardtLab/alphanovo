#!/bin/bash
#SBATCH --job-name=predict_synthetic
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/inference.log

BASE="/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic/inference_synthetic"
CHECKPOINT="/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/last.ckpt"

uv run python scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.peak_path="$BASE/flat_input" \
  inference.output_path="$BASE/output" \
  inference.compute_metrics=true \
  inference.save_speclib=true \
  model.dim_model=512 \
  logs=inference \
  loaders=h100
