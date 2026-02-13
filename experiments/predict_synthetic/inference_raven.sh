#!/bin/bash
#SBATCH --job-name=predict_synthetic
#SBATCH --partition=gpu
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=18
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --array=0-49
#SBATCH --output=logs/inference_raven_%a.log

CHECKPOINT="/u/phih/Documents/Git/alphanovo/data/checkpoints/last.ckpt"
BASE="/ptmp/phih/alphanovo_synthetic"
FILE_INDEX=$SLURM_ARRAY_TASK_ID

srun uv run python scripts/inference.py \
  inference.model.checkpoint="$CHECKPOINT" \
  inference.peak_path="$BASE/flat_input" \
  inference.output_path="$BASE/output" \
  inference.compute_metrics=true \
  inference.save_speclib=true \
  inference.file_index="$FILE_INDEX" \
  model.dim_model=512 \
  logs=inference \
  loaders=a100
