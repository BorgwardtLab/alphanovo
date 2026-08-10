#!/bin/bash
#SBATCH --job-name=kscope_dark_full
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-24%8
#SBATCH --output=.context/dark-full-genome/logs/%A_%a.out
#SBATCH --error=.context/dark-full-genome/logs/%A_%a.err

# Re-run the dark-proteome cohort against the whole genome.
#
# The 25 published runs searched `.context/bag-seed-benchmark/subset/reference.fa` -- chromosomes 1,
# 11 and 18, 464 Mb of 3,100 -- because that file was built as a speed fixture for an unrelated
# bag-seed sweep and `.context/dark/rerun.sbatch` then adopted it. CDS is the FDR anchor stratum, so
# searching 15% of the genome starved the anchor and no stratum could calibrate. Measured on C7 with
# identical predictions and settings, reference the only variable: 1,221 -> 5,736 CDS anchor rows,
# minimum q 0.01666 -> 0.00132, 0 -> 4,699 accepted.
#
# Inputs are the raw `mpnst`/`plasma` prediction sets rather than the published `*_anyion` sets.
# Both use any annotated fragment ion to cover a cleavage, but `*_anyion` additionally applies
# positional mass-equivalent competition. This launcher therefore changes the bag population as
# well as the reference and cannot isolate either effect; it is retained only as the producer of
# the named `.context/dark-full-genome` measurement.
#
# Sizing is measured, not guessed: one full-genome sample at 32 workers took 25:58 wall and 5.14 GB
# peak RSS, so 24 workers and 48 GB carry a wide margin. Whole-genome runs are no slower than the
# subset runs they replace -- the search is bounded by reference size, and the subset spent its time
# on a denser hit rate.
set -euo pipefail

MANIFEST=.context/cohort-annotation-check/samples.tsv
[[ -f "$MANIFEST" ]] || { echo "FATAL: missing $MANIFEST" >&2; exit 1; }

TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as its declared SLURM array}"
LINE=$(sed -n "$((TASK_ID + 1))p" "$MANIFEST")
[[ -n "$LINE" ]] || { echo "FATAL: no manifest row $TASK_ID" >&2; exit 1; }
IFS=$'\t' read -r COHORT STEM <<< "$LINE"

PRED_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_mleb_05396
PREDICTIONS="$PRED_ROOT/$COHORT/${STEM}_predictions.csv"
if [[ "$COHORT" == "plasma" ]]; then
  SPECTRUM_HDF="/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf/${STEM}.hdf"
else
  # The HDF must be the one the predictions were decoded from -- `runs.tsv` names raw/hdf, not the
  # older alphanovo_old copy, and spec_idx only means the same thing within one file.
  SPECTRUM_HDF="/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DDA/raw/hdf/${STEM}.hdf"
fi

GENOME=/fs/pool/pool-hartout/alphanovo/tools/genome
REF_FASTA="$GENOME/homo_sapiens.110.fasta"
GTF="$GENOME/homo_sapiens.110.gtf"
OUT_DIR="$PWD/.context/dark-full-genome/runs/${COHORT}_${STEM}"

for path in "$PREDICTIONS" "$SPECTRUM_HDF" "$REF_FASTA" "$GTF"; do
  [[ -f "$path" ]] || { echo "FATAL: missing $path" >&2; exit 1; }
done

if [[ -f "$OUT_DIR/psm_results.parquet" ]]; then
  echo "SKIP: complete output for $COHORT/$STEM: $OUT_DIR"
  exit 0
fi

mkdir -p "$OUT_DIR" .context/dark-full-genome/logs
echo "RUN: task=$TASK_ID cohort=$COHORT stem=$STEM workers=$SLURM_CPUS_PER_TASK"

/usr/bin/time -v uv run kaleidoscope run \
  --sample "$STEM" \
  --predictions "$PREDICTIONS" \
  --spectrum-hdf "$SPECTRUM_HDF" \
  --ref-fasta "$REF_FASTA" \
  --gtf "$GTF" \
  --out-dir "$OUT_DIR" \
  --q-cutoff 0.01 \
  --n-workers "$SLURM_CPUS_PER_TASK"

[[ -f "$OUT_DIR/psm_results.parquet" ]] || { echo "FATAL: no psm_results for $COHORT/$STEM" >&2; exit 1; }
echo "DONE: $COHORT/$STEM -> $OUT_DIR"
