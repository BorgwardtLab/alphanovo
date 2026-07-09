#!/bin/bash
#SBATCH -J rnovafig
#SBATCH -p p.hpcl94c
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/rnovafig_%A.log
# Re-render the HLA-I binder-curve figure once RNovA's binder + eval land (5 -> 6 models). Headless (Agg).
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
uv run python experiments/immunopeptidomics/hla_1/make_pxd6939_hla1_figure.py
echo "PXD6939 HLA1 FIGURE RENDERED $(date)"
