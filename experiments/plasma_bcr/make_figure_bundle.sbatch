#!/bin/bash
# Assemble per-variant paper-figure bundles: regenerate the publication hero spectra,
# pull in the claim-strengthening result tables (E1-E5) + the consolidated summary,
# render the vector panels, and zip the result to the submitting user's home dir.
#SBATCH --job-name=fig_bundle
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/figure_bundle_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/figure_bundle_%j.err
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
BUNDLE="$OUT/figure_bundle"
ZIP="$HOME/plasma_bcr_figure_bundle.zip"
HDFBASE=/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA
VARIANTS=(peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp)
export PYTHONUNBUFFERED=1
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
cd "$REPO"
echo "start=$(date -Is) host=$(hostname)"

# 1. Regenerate the publication hero spectra (sequence/fragment ladder + de-cluttered
#    b/y labels) into each variant's source results dir, replacing any stale heroes.
for tag in "${VARIANTS[@]}"; do
  RD="$OUT/results_fulldepth_$tag"
  rm -f "$RD"/17_fragment_evidence/hero_*
  PLASMA_BCR_RESULTS_DIR="$RD" uv run python experiments/plasma_bcr/17_fragment_evidence.py \
    --results-dir "$RD" --hdf-dir "$HDFBASE/alphanovo_multislope_fragann_comp02_$tag"
done

# 2. Assemble bundles (panels' data + claim tables + heroes + summary + code).
rm -rf "$BUNDLE"
uv run python experiments/plasma_bcr/make_figure_bundle.py

# 3. Render the vector panels per variant.
for tag in "${VARIANTS[@]}"; do
  RD="$BUNDLE/$tag"
  export PLASMA_BCR_POOL_DIR="$RD/pool_records"
  uv run python experiments/plasma_bcr/14_main_figure.py \
    --results-dir "$RD/data" --figures-dir "$RD/figures" --formats pdf,svg
  uv run python experiments/plasma_bcr/15_supplement.py \
    --results-dir "$RD/data" --figures-dir "$RD/figures" --rarefaction-results-dir "$RD/data" --formats pdf,svg
done

# 4. Zip to home.
rm -f "$ZIP"
( cd "$BUNDLE" && zip -rq "$ZIP" . )
echo "ZIP=$ZIP size=$(du -h "$ZIP" | cut -f1)"
echo "done=$(date -Is)"
