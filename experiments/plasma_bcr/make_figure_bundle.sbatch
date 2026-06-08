#!/bin/bash
# Assemble per-variant paper-figure bundles (data + pool_records + vector panels + code)
# and zip the result to the submitting user's home dir.
#SBATCH --job-name=fig_bundle
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/figure_bundle_build_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/figure_bundle_build_%j.err
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
BUNDLE="$OUT/figure_bundle"
ZIP="$HOME/plasma_bcr_figure_bundle.zip"
cd "$REPO"
echo "start=$(date -Is) host=$(hostname)"

rm -rf "$BUNDLE"
uv run python experiments/plasma_bcr/make_figure_bundle.py

for tag in peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp; do
  RD="$BUNDLE/$tag"
  export PLASMA_BCR_POOL_DIR="$RD/pool_records"
  uv run python experiments/plasma_bcr/14_main_figure.py \
    --results-dir "$RD/data" --figures-dir "$RD/figures" --formats pdf,svg
  uv run python experiments/plasma_bcr/15_supplement.py \
    --results-dir "$RD/data" --figures-dir "$RD/figures" --rarefaction-results-dir "$RD/data" --formats pdf,svg
done

rm -f "$ZIP"
( cd "$BUNDLE" && zip -rq "$ZIP" . )
echo "ZIP=$ZIP size=$(du -h "$ZIP" | cut -f1)"
echo "done=$(date -Is)"
