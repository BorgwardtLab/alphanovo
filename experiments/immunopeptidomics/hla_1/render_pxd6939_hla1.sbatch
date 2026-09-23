#!/bin/bash
#SBATCH -J hla1fig
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/hla1fig_%A.log
# Render the retained PXD006939 HLA-I length and motif panels.
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror
echo "PXD6939 HLA1 FIGURE RENDERED $(date)"
