#!/bin/bash
# len-8 repertoire/decoy matching null, apples-to-apples with the existing len-7 and
# len-9 runs (same variant, 200 shuffles). Untracked helper.
#SBATCH --job-name=pbcr_null_len8
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth_peptdeep_retrained_2pp/null_len8_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth_peptdeep_retrained_2pp/null_len8_%j.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/custom_prism
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PLASMA_BCR_POOL_DIR="$OUT/pools_fulldepth"
export PLASMA_BCR_RESULTS_DIR="$OUT/results_fulldepth_peptdeep_retrained_2pp"

cd "$REPO"
echo "host=$(hostname) start=$(date -Is) cpus=$SLURM_CPUS_PER_TASK"

uv run python experiments/plasma_bcr/13_matching_null.py \
  --n-shuffles 200 --workers "${SLURM_CPUS_PER_TASK}" --min-len 8 \
  --out-dir "$PLASMA_BCR_RESULTS_DIR/13_matching_null_len8"

echo "=== len-8 null_summary.tsv ==="
cat "$PLASMA_BCR_RESULTS_DIR/13_matching_null_len8/null_summary.tsv"
echo "done=$(date -Is)"
