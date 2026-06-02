#!/bin/bash
#SBATCH --job-name=isoabl
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=120G
#SBATCH --time=03:00:00
set -euo pipefail

MODE="$1"     # no_penalty | ppm | window
PEAK="$2"     # hdf file or directory
OUT="$3"      # output dir (shared across modes)

# Repo root resolved from this script's location (experiments/isolation_window_ablation/).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
CKPT="${CKPT:-/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/151655/model-epoch17-step069642-peprecall0.3058.ckpt}"

cd "$REPO"
nvidia-smi --query-gpu=name --format=csv,noheader || true

exec .venv/bin/python experiments/isolation_window_ablation/run_ablation.py \
  +isolation_window_ablation=default \
  "isolation_window_ablation.modes=[$MODE]" \
  logs.wandb.enable=False logs.comet.enable=False logs.tb.enable=False logs.csv.enable=False \
  "logs.path=$OUT/hydra_$MODE" \
  inference.model.checkpoint="$CKPT" \
  inference.peak_path="$PEAK" \
  inference.output_path="$OUT" \
  model.prediction_method=constrained \
  data.dataset_type=in_memory \
  compute.accelerator=gpu \
  compute.devices=1 \
  loaders=h100
