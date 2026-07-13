#!/usr/bin/bash
#SBATCH --job-name=tto-full-diann
#SBATCH --partition=p.hpcl92
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=14-00:00:00
#SBATCH --array=0-3
#SBATCH --output=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/slurm/%A_%a_search.out

set -euo pipefail
WORKTREE=/fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/worktrees/feat-tto-full-finetune
DIA_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/dia_union
CONDITIONS=(C12 C9 C8 D2)
CONDITION=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$DIA_ROOT/conditions/$CONDITION"
ln -sfn "$DIA_ROOT/speclib.tsv" "$DIA_ROOT/conditions/$CONDITION/speclib.tsv"
ln -sfn "$DIA_ROOT/extended.fasta" "$DIA_ROOT/conditions/$CONDITION/extended.fasta"
cd "$WORKTREE"
uv run --no-sync python scripts/dia_search.py search --config "$DIA_ROOT/configs/$CONDITION.yaml"
