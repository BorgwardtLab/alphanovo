#!/usr/bin/env bash
# Re-run origin assignment for the paired plasma cohort under a chosen matching relation.
#
# The mass-equivalent DIA tree carries searches only, so its origin tables have to be
# built here rather than repointed. Expansion happens on the query side: each accepted
# peptide searches for itself and for every string one mass-equivalent substitution away,
# which turns ~50k peptides into ~1.7M search strings scanned against the reference
# proteome, the 18 repertoire FASTAs (1.08 GB) and the per-donor variant proteomes.
#
# Usage:
#   sbatch experiments/peptide_prism/run_personal_origins.sbatch                 # mass-equivalent
#   MATCHING=exact sbatch experiments/peptide_prism/run_personal_origins.sbatch  # exact control
#SBATCH --job-name=plasma-personal-origins
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
set -euo pipefail

MATCHING="${MATCHING:-mass-equiv}"
FIGURE_DATA="${FIGURE_DATA:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data}"
COHORT_ROOT="${COHORT_ROOT:-$FIGURE_DATA/dia_search/lab_cohort_holdout_per_run_mass_equiv}"
REFERENCE_FASTA="${REFERENCE_FASTA:-/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta}"
IG_MANIFEST="${IG_MANIFEST:-$FIGURE_DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv}"
WGS_FASTA_DIR="${WGS_FASTA_DIR:-/fs/pool/pool-mann-borgwardt/alphanovo/wgs/fasta}"
# Must be the predictions this cohort's search FASTA was built from: the origin assignment reads
# them for the unresolved region and the carbamidomethyl spelling the DIA report drops, so a
# mismatched pair would describe one run's peptides with another run's evidence. Override both
# together or neither.
PREDICTIONS="${PREDICTIONS:-/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_no_pxd006939_ptm_holdout/plasma}"
OUT_DIR="${OUT_DIR:-$COHORT_ROOT/personal_origins}"

case "$MATCHING" in
  mass-equiv | exact) ;;
  *)
    echo "MATCHING must be mass-equiv or exact, got: $MATCHING" >&2
    exit 1
    ;;
esac

# Never silently overwrite a frozen table: a rerun goes to a fresh directory or fails.
if [ -e "$OUT_DIR" ]; then
  echo "output directory already exists: $OUT_DIR" >&2
  exit 1
fi

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
uv run --frozen python experiments/plasma/personal_origins.py run \
  --search-dir "$COHORT_ROOT/combined_search_diann" \
  --reference-fasta "$REFERENCE_FASTA" \
  --ig-manifest "$IG_MANIFEST" \
  --wgs-fasta-dir "$WGS_FASTA_DIR" \
  --predictions-dir "$PREDICTIONS" \
  --out-dir "$OUT_DIR" \
  "--$MATCHING"
