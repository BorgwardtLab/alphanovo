#!/bin/bash
# E6: AlphaNovo recovery of individual WGS germline variants from plasma de novo peptides.
# Per model variant: scan non-canonical de novo peptides against each WGS donor's mutated
# proteins, build the recovery matrix, derive the positional Ind{N}<->s{N} mapping (anchored
# by cohort-private variants), and render the recovery panel. Light (variant pools ~2 MB).
#SBATCH --job-name=pbcr_wgs
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/wgs_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/wgs_%j.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
VARIANTS=(peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp)
cd "$REPO"
export PYTHONUNBUFFERED=1
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_WGS=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/wgs
echo "start=$(date -Is) host=$(hostname)"

for v in "${VARIANTS[@]}"; do
  RD="$OUT/results_fulldepth_$v"
  echo "===== $v ====="
  PLASMA_BCR_RESULTS_DIR="$RD" uv run python experiments/plasma/bcr/wgs_variant_recovery.py \
    --results-dir "$RD" --mapping positional
  PLASMA_BCR_RESULTS_DIR="$RD" uv run python experiments/plasma/bcr/wgs_variant_figure.py \
    --results-dir "$RD" --figures-dir "$RD/figures"
done
echo "done=$(date -Is)"
