#!/bin/bash
#SBATCH -J rnovafin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 06:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/rnovafin_%A.log
# Class-I binder recovery for the RNovA HLA-I predictions (rnova.sbatch's own binder step is class-II).
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
SHARED=experiments/immunopeptidomics/shared
[ -e "$BENCH/predictions_rnova" ] || ln -s "$BENCH/predictions/rnova" "$BENCH/predictions_rnova"
uv run python "$SHARED/binder_recovery_classI.py" rnova "$BENCH/binder_rnova.csv"
echo "RNOVA HLA1 BINDER DONE $(date +%T)"
