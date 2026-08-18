#!/bin/bash
# Full-depth IgBLAST for a single BCR-seq sample. Sample number comes from the
# SAMPLE environment variable (set via sbatch --export); thread count tracks the
# allocated cores. Submitted once per sample by submit_igblast_proportional.sh with
# cores proportional to library size, so all samples finish at roughly the same time.
#SBATCH --job-name=pbcr_igblast
#SBATCH --partition=p.hpcl94c
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=24:00:00

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
EXP="$REPO/experiments/plasma/bcr"
OUT_ROOT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/igblast_fulldepth

: "${SAMPLE:?set SAMPLE via --export}"

cd "$EXP"
export PATH="$EXP/.pixi/envs/default/bin:$PATH"

echo "host=$(hostname) sample=S${SAMPLE} cpus=${SLURM_CPUS_PER_TASK} start=$(date -Is)"

uv run python 04_igblast.py run-sample \
  --sample "${SAMPLE}" \
  --n-reads 0 \
  --threads "${SLURM_CPUS_PER_TASK}" \
  --out-root "$OUT_ROOT"

echo "done sample=S${SAMPLE} end=$(date -Is)"
