#!/usr/bin/bash
#SBATCH --job-name=tto-full-infer
#SBATCH --partition=p.hpcl93
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-7%8
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_infer_production.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_v1
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
cd "$WORKTREE"
CONFIG_NAME=$(uv run --no-sync python -c 'import json,sys; value=json.load(open(sys.argv[1]))["selected"]; assert value; print(value)' "$OUTPUT_ROOT/dia_union/promotion.json")
CONFIG_INDEX=${CONFIG_NAME#config_}
uv run --no-sync python scripts/tto_batch.py infer-full-finetune-production \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --output-dir "$OUTPUT_ROOT/production" \
  --config-index "$CONFIG_INDEX" \
  --injection "$CONDITION"
