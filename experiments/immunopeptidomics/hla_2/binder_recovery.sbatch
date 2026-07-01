#!/bin/bash
#SBATCH -J hla2_binrec
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem 32G
#SBATCH -t 08:00:00
#SBATCH --array=1-6%6
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
export NMII_WORKERS=6
EXT=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/captan
MODELS=(alphanovo casanovo instanovo instanovoplus modanovo primenovo)
model=${MODELS[$((SLURM_ARRAY_TASK_ID - 1))]}
echo "=== binder_recovery $model $(date +%T) on $(hostname) ==="
uv run python experiments/immunopeptidomics/hla_2/binder_recovery.py "$model" "$EXT/binder_recovery_$model.csv"
echo "=== done $model $(date +%T) ==="
