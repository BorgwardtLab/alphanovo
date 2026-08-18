#!/bin/bash
# Full-depth IgBLAST for all 18 BCR-seq samples, one array task per sample.
# CPU-only partition; external tools (igblastn, pRESTO, makeblastdb) come from the
# pixi env under experiments/plasma/bcr/.pixi, the orchestrator runs under uv.
#SBATCH --job-name=plasma_bcr_igblast
#SBATCH --partition=p.hpcl94c
#SBATCH --array=1-18
#SBATCH --cpus-per-task=32
# Scale memory with CPUs: node is ~5989 MB/core (2.3 TB / 384 cores), so 5900 MB/cpu
# fills the node proportionally (384 cpus x 5900 MB < 2.3 TB) and tracks cpus-per-task.
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=24:00:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results/04_igblast/slurm_S%a_%A.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results/04_igblast/slurm_S%a_%A.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
EXP="$REPO/experiments/plasma/bcr"
OUT_ROOT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/igblast_fulldepth

cd "$EXP"
export PATH="$EXP/.pixi/envs/default/bin:$PATH"

echo "host=$(hostname) sample=S${SLURM_ARRAY_TASK_ID} cpus=${SLURM_CPUS_PER_TASK} start=$(date -Is)"

uv run python 04_igblast.py run-sample \
  --sample "${SLURM_ARRAY_TASK_ID}" \
  --n-reads 0 \
  --threads "${SLURM_CPUS_PER_TASK}" \
  --out-root "$OUT_ROOT"

echo "done sample=S${SLURM_ARRAY_TASK_ID} end=$(date -Is)"
