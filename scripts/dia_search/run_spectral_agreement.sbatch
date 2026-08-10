#!/bin/bash
# Predicted-vs-observed MS2 agreement for one cohort's non-CDS peptides.
# Runs on p.hpcl91, the partition generate_speclib.py uses, for two reasons: peptdeep
# predicts MS2 on the GPU, and the PEP 723 environment builds numpy 1.26 from source when
# no wheel matches, which needs GCC >= 8.4. The CPU partition p.hpcl94c ships GCC 7.5 and
# that build fails there.
#
# Submit with the four paths set:
#
#   PEPTIDES=$P/mpnst_peptides_by_category.tsv \
#   PREDICTIONS=$PRED/mpnst HDF=$RAW/hdf OUT=$P/spectral_agreement \
#     sbatch scripts/dia_search/run_spectral_agreement.sbatch
#SBATCH --job-name=spectral-agreement
#SBATCH --partition=p.hpcl91
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# Logs go next to the results, not into the repository working tree.
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --chdir=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs
set -euo pipefail
: "${PEPTIDES:?set PEPTIDES to a TSV with peptide and category columns}"
: "${PREDICTIONS:?set PREDICTIONS to the cohort prediction directory}"
: "${HDF:?set HDF to the directory of <source_file>.hdf spectrum files}"
: "${OUT:?set OUT to the destination directory}"
REPO="${SPECTRAL_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
# --python 3.11 pins the interpreter so uv resolves for this platform. Without it, script
# mode resolves across the whole requires-python range and falls back to the numpy source
# distribution, which needs GCC >= 8.4 and fails on every node here.
uv run --script --python 3.11 scripts/dia_search/spectral_agreement.py \
  --peptides-tsv "$PEPTIDES" \
  --predictions-dir "$PREDICTIONS" \
  --hdf-dir "$HDF" \
  --out-dir "$OUT" \
  ${SPECTRAL_EXTRA:-}
