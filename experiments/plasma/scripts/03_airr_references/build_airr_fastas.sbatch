#!/usr/bin/env bash
#SBATCH --job-name=ig_fasta_generation
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00

set -euo pipefail

airr_dir=${1:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/igblast_fulldepth}
out_dir=${2:-output/plasma/airr}
scratch_dir=${TMPDIR:-/scratch/$USER}
mkdir -p "$scratch_dir"
uv run --no-sync python experiments/plasma/scripts/03_airr_references/build_airr_fastas.py \
    --airr-dir "$airr_dir" --out-dir "$out_dir" --scratch-dir "$scratch_dir" --workers "$SLURM_CPUS_PER_TASK"
