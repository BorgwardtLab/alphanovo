#!/usr/bin/bash
#SBATCH --job-name=tto-epoch-rank
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%j_rank.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
OUTPUT_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1
DIA_ROOT=$OUTPUT_ROOT/dia_union_8condition
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py aggregate \
  --input-dir "$DIA_ROOT/conditions" \
  --output "$DIA_ROOT/pooled_config_results.csv" \
  --expected-conditions 8
uv run --no-sync python scripts/tto_dia_union.py rank-full-finetune-screen \
  --pooled-results "$DIA_ROOT/pooled_config_results.csv" \
  --grid experiments/tto/full_finetune_epoch_scaling_v1/grid.csv \
  --output "$DIA_ROOT/promotion.json" \
  --reference-config vector_config_02
