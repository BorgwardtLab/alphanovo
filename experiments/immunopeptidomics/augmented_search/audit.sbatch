#!/usr/bin/env bash
#SBATCH --job-name=an-pxd6939-fasta-audit
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --nice=10000
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/slurm/%j_audit.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd006939_alphanovo_per_run_fasta/slurm/%j_audit.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
SCRIPT="$REPO/experiments/immunopeptidomics/augmented_search/build.py"
cd "$REPO"
exec /fs/home/hartout/.local/bin/uv run --frozen --no-sync python "$SCRIPT" audit
