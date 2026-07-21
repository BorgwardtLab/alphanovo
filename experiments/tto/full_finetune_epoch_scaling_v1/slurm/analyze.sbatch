#!/usr/bin/bash
#SBATCH --job-name=tto-epoch-analyze
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/slurm/%A_%a_analyze.out

set -euo pipefail
WORKTREE=${SLURM_SUBMIT_DIR:?}
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/dia_union_8condition
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py analyze-condition \
  --membership "$DIA_ROOT/membership.csv" \
  --condition "$CONDITION" \
  --report "$DIA_ROOT/conditions/$CONDITION/search_HumanP1_${CONDITION}_DIA_diann/report.parquet" \
  --output "$DIA_ROOT/conditions/$CONDITION/condition_results.csv"
