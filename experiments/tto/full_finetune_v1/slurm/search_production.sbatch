#!/usr/bin/bash
#SBATCH --job-name=tto-full-prod-diann
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=14-00:00:00
#SBATCH --array=0-7
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_search_production.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/production/dia_union
CONDITIONS=(C11 C12 D1 D2 C7 C8 C9 C10)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$DIA_ROOT/conditions/$CONDITION"
ln -sfn "$DIA_ROOT/speclib.tsv" "$DIA_ROOT/conditions/$CONDITION/speclib.tsv"
ln -sfn "$DIA_ROOT/extended.fasta" "$DIA_ROOT/conditions/$CONDITION/extended.fasta"
cd "$WORKTREE"
uv run --no-sync python scripts/dia_search.py search --config "$DIA_ROOT/configs/$CONDITION.yaml"
