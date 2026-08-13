#!/bin/bash
# Predicted-versus-observed MS2 agreement for the MPNST non-CDS peptides.
# p.hpcl91 provides a GPU and a compiler new enough for the Python 3.11
# PeptDeep environment; the CPU partition's GCC 7.5 cannot build numpy 1.26.
#SBATCH --job-name=mpnst-spectral-agreement
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --chdir=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/config.sh"
: "${PRISM_HDF_DIR:?set PRISM_HDF_DIR to the directory of <source_file>.hdf files}"
cd "$PRISM_REPO"

# Script mode isolates PeptDeep's Python 3.11 and numpy<2 requirements from the
# repository's Python 3.13 environment.
uv run --script --python 3.11 scripts/peptide_prism/spectral_agreement.py \
  --peptides-tsv "$PRISM_PEPTIDES_TSV" \
  --predictions-dir "$PRISM_PREDICTIONS_DIR" \
  --hdf-dir "$PRISM_HDF_DIR" \
  --out-dir "$PRISM_SPECTRAL_OUTPUT_DIR" \
  --min-score "$PRISM_SPECTRAL_MIN_SCORE" \
  --max-per-group "$PRISM_SPECTRAL_MAX_PER_GROUP" \
  --max-fragment-charge "$PRISM_SPECTRAL_MAX_FRAGMENT_CHARGE" \
  --tolerance-ppm "$PRISM_SPECTRAL_TOLERANCE_PPM"
