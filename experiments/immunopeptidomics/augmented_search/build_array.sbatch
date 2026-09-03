#!/usr/bin/env bash
#SBATCH --job-name=an-pxd6939-fasta
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=1-91%64
#SBATCH --nice=10000
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/slurm/%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/slurm/%A_%a.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
SCRIPT="$REPO/experiments/immunopeptidomics/augmented_search/build.py"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$REPO"
exec /fs/home/hartout/.local/bin/uv run --frozen --no-sync python "$SCRIPT" build --line "$SLURM_ARRAY_TASK_ID"
