#!/usr/bin/bash
#SBATCH --job-name=tto-epoch-union
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%j_union.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
DIA_ROOT=$OUTPUT_ROOT/dia_union_8condition
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py build-screen \
  --manifest "$BATCH_ROOT/manifest.yaml" \
  --sweep-root "$OUTPUT_ROOT" \
  --grid experiments/tto/full_finetune_epoch_scaling_v1/grid.csv \
  --control-grid experiments/tto/full_finetune_epoch_scaling_v1/controls_8condition.csv \
  --output-dir "$DIA_ROOT" \
  --condition C11 --condition C12 --condition D1 --condition D2 \
  --condition C7 --condition C8 --condition C9 --condition C10
