#!/bin/bash
#SBATCH --job-name=predict_synthetic_mig
#SBATCH --partition=p.hpcl91
#SBATCH --nodelist=hpcl9101
#SBATCH --gres=gpu:h100_pcie_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/inference_mig_%a.log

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
  loaders=mig_2g
