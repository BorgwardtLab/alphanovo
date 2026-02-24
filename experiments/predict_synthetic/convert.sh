#!/bin/bash
#SBATCH --job-name=convert_predicted_libs
#SBATCH --partition=p.hpcl8,p.hpcl93,p.hpcl94c
#SBATCH --array=0-49
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/convert_%a.log

BASE="/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm_synthetic"
INPUT_DIR="$BASE/run_1520463"
CONVERTED_DIR="$BASE/inference_synthetic/flat_input"

uv run python scripts/convert_predicted_lib.py \
  --input-dir "$INPUT_DIR" \
  --output-dir "$CONVERTED_DIR" \
  --file-index "$SLURM_ARRAY_TASK_ID"
