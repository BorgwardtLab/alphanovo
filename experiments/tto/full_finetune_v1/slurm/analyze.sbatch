#!/usr/bin/bash
#SBATCH --job-name=tto-full-analyze
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_analyze.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/dia_union
CONDITIONS=(C12 C9 C8 D2)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
cd "$WORKTREE"
uv run --no-sync python scripts/tto_dia_union.py analyze-condition \
  --membership "$DIA_ROOT/membership.csv" \
  --condition "$CONDITION" \
  --report "$DIA_ROOT/conditions/$CONDITION/search_HumanP1_${CONDITION}_DIA_diann/report.parquet" \
  --output "$DIA_ROOT/conditions/$CONDITION/condition_results.csv"
