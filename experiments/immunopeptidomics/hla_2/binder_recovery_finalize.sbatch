#!/bin/bash
#SBATCH -J hla2_binrec_fig
#SBATCH -p p.hpcl94c
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH -t 00:30:00
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
echo "=== render logo+binder-recovery figure $(date +%T) ==="
uv run python experiments/immunopeptidomics/hla_2/make_logo_binder_recovery.py
echo "=== figure done $(date +%T) ==="
