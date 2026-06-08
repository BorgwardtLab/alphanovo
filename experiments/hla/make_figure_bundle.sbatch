#!/bin/bash
# Assemble the self-contained HLA figure bundle (cached data + reference + vector panels
# + vendored code) and zip it to the submitting user's home dir. Renders all panels in
# cached mode, then re-renders from the vendored code to prove the bundle is offline-self-contained.
#SBATCH --job-name=hla_fig_bundle
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figure_bundle_build_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figure_bundle_build_%j.err
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/logo_plot_pipeline
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla
BUNDLE="$OUT/figure_bundle"
ZIP="$HOME/hla_figure_bundle.zip"
cd "$REPO"
echo "start=$(date -Is) host=$(hostname)"

rm -rf "$BUNDLE"
uv run python experiments/hla/make_figure_bundle.py

# Render the shipped panels from the bundle's own cached data, using the repo env.
uv run python experiments/hla/plot_reference_binder_counts.py \
  --cached-dir "$BUNDLE/data" --reference-dir "$BUNDLE/data/reference" \
  --output-dir "$BUNDLE/figures" --formats pdf,svg

# Validation: render again from the vendored code dir so the bundle's own alphanovo stub
# shadows the installed package, proving the downloadable bundle is self-contained.
VALIDATE=$(mktemp -d)
( cd "$BUNDLE/code" && uv run --project "$REPO" python plot_reference_binder_counts.py \
    --cached-dir "$BUNDLE/data" --reference-dir "$BUNDLE/data/reference" \
    --output-dir "$VALIDATE" --formats svg )
n_panels=$(find "$VALIDATE" -name '*.svg' | wc -l)
echo "vendored-path validation: ${n_panels}/14 panels"
[ "$n_panels" -eq 14 ] || { echo "FAIL: vendored bundle did not render 14 panels"; exit 1; }
rm -rf "$VALIDATE"

rm -f "$ZIP"
( cd "$BUNDLE" && zip -rq "$ZIP" . )
echo "ZIP=$ZIP size=$(du -h "$ZIP" | cut -f1)"
echo "bundle_du=$(du -sh "$BUNDLE" | cut -f1)"
echo "done=$(date -Is)"
