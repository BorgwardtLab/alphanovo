#!/bin/bash
# One full-depth analysis stage, sharing the prebuilt mmap pool artifacts. STAGE is
# set via --export. The three stages are independent and run as parallel jobs:
#   chain        05 match -> 06 cRAP screen -> 07 report -> 08 region overlap
#   rarefaction  12 (caveat 1)
#   nulls        13 (caveat 3)
#SBATCH --job-name=pbcr_analysis
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=06:00:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/analysis_%x_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/analysis_%x_%j.err

set -euo pipefail
: "${STAGE:?set STAGE via --export (chain|rarefaction|nulls)}"

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
EXP="$REPO/experiments/plasma_bcr"
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PLASMA_BCR_POOL_DIR="$OUT/pools_fulldepth"
export PLASMA_BCR_RESULTS_DIR="$OUT/results_fulldepth"
export PATH="$EXP/.pixi/envs/default/bin:$PATH"   # blastp for step 06

cd "$REPO"
echo "host=$(hostname) stage=$STAGE start=$(date -Is)"

case "$STAGE" in
  chain)
    uv run python experiments/plasma_bcr/05_match_peptides_to_bcr.py
    uv run python experiments/plasma_bcr/06_local_blast.py --threads "${SLURM_CPUS_PER_TASK}"
    uv run python experiments/plasma_bcr/07_final_report.py
    uv run python experiments/plasma_bcr/08_cdr_overlap.py
    ;;
  rarefaction)
    uv run python experiments/plasma_bcr/12_depth_rarefaction.py
    ;;
  nulls)
    uv run python experiments/plasma_bcr/13_matching_null.py \
      --n-shuffles 200 --workers "${SLURM_CPUS_PER_TASK}" --min-len "${NULL_MIN_LEN:-7}" \
      --out-dir "$PLASMA_BCR_RESULTS_DIR/13_matching_null${NULL_TAG:-}"
    ;;
  *) echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
echo "done stage=$STAGE end=$(date -Is)"
