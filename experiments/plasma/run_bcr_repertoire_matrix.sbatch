#!/bin/bash
# One task per BCR repertoire: each searches all 18 donors' private plasma peptides against one
# donor's full-depth pool, so the 380 M-residue text is loaded once per column instead of once
# per cell. CPU only -- the matching is Aho-Corasick and the bag layer, neither of which touches
# a GPU, so this belongs on the CPU partition.
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=bcr_matrix
#SBATCH --array=1-18
#SBATCH --output=logs/slurm_logs/bcr_matrix_%A_%a.out
#SBATCH --error=logs/slurm_logs/bcr_matrix_%A_%a.err

set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/personal-proteome-panel
# Called directly rather than activated: under `set -u` the activate script returns before it
# exports PATH, which leaves `python` pointing at the conda install that shadows this venv.
PY=.venv/bin/python
export PYTHONUNBUFFERED=1

"$PY" -m experiments.plasma.bcr_repertoire_matrix column --donor-index "$SLURM_ARRAY_TASK_ID"
