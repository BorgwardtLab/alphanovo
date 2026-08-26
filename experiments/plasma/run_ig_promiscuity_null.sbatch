#!/usr/bin/env bash
# Measure the repertoire match and promiscuity rates against a composition-preserving null.
#
# Ten scrambles per queried peptide, both arms asked the same question against the same 18
# repertoires by exact substring, reported per resolved length. One automaton covers both arms and
# each repertoire is scanned once, so the replicate count costs search strings rather than passes
# over a gigabyte of protein: the whole measurement is minutes, not the hours the shuffle-and-scan
# null it replaces took.
#
# Usage:
#   sbatch experiments/plasma/run_ig_promiscuity_null.sbatch
#   REPLICATES=25 sbatch experiments/plasma/run_ig_promiscuity_null.sbatch   # tighter null
#SBATCH --job-name=plasma-promiscuity-null
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_logs/%x_%j.out
#SBATCH --error=logs/slurm_logs/%x_%j.err
set -euo pipefail

FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
COHORT="${COHORT:-$FIGURE_DATA/dia_search/lab_cohort_jbd_epoch08_per_run}"
IG_MANIFEST="${IG_MANIFEST:-$FIGURE_DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv}"
# Must be the predictions this cohort's search FASTA was built from: the null reads them for each
# peptide's unresolved region, which is what its resolved length is measured on. A mismatched pair
# would bucket the curve by one run's bags and the other run's peptides.
PREDICTIONS="${PREDICTIONS:-/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_joint_bidirectional_epoch08/plasma}"
OUT_DIR="${OUT_DIR:-$COHORT/ig_promiscuity_null}"
REPLICATES="${REPLICATES:-10}"
SEED="${SEED:-12345}"

# Never silently overwrite a measurement the figure's methods note quotes: a rerun goes to a fresh
# directory or fails.
if [ -e "$OUT_DIR" ]; then
  echo "output directory already exists: $OUT_DIR" >&2
  exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
cd "$(git rev-parse --show-toplevel)/experiments/plasma"
export PYTHONUNBUFFERED=1

../../.venv/bin/python ig_promiscuity_null.py run \
  --search-dir "$COHORT/combined_search_diann" \
  --ig-manifest "$IG_MANIFEST" \
  --predictions-dir "$PREDICTIONS" \
  --out-dir "$OUT_DIR" \
  --replicates "$REPLICATES" \
  --seed "$SEED"
