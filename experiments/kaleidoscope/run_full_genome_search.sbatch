#!/bin/bash
#SBATCH --job-name=kscope_fullgenome
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=.context/conservatism-audit/logs/fullgenome_%j.out
#SBATCH --error=.context/conservatism-audit/logs/fullgenome_%j.err

# Search one sample against the whole genome instead of the three-chromosome subset the published
# dark-proteome runs used.
#
# Why: `.context/bag-seed-benchmark/subset/reference.fa` holds chromosomes 1, 11 and 18 only --
# 464 Mb of roughly 3,100 -- because it was built as a fixture for the bag-seed tuning benchmark.
# `.context/dark/rerun.sbatch` then adopted that fixture as the reference for the dark-proteome
# analysis. A peptide translated anywhere else in the genome cannot be found as a target there, and
# the decoy space shrinks by the same factor, which raises the achievable q floor. This run is the
# controlled comparison: identical predictions, identical settings, only the reference differs.
#
# The predictions are the rank00 slice already searched against the subset in
# `.context/beam-competition/runs/<stem>/rank00`, so subset and whole-genome results are directly
# comparable.

set -euo pipefail
: "${STEM:?set STEM to the run basename}"
: "${PREDICTIONS:?set PREDICTIONS to the prediction CSV}"
: "${SPECTRUM_HDF:?set SPECTRUM_HDF to the matching spectrum HDF}"

GENOME=/fs/pool/pool-hartout/alphanovo/tools/genome
REF_FASTA="$GENOME/homo_sapiens.110.fasta"
GTF="$GENOME/homo_sapiens.110.gtf"
OUT_DIR="$PWD/.context/conservatism-audit/full-genome/$STEM"

for path in "$PREDICTIONS" "$SPECTRUM_HDF" "$REF_FASTA" "$GTF"; do
  [[ -f "$path" ]] || { echo "FATAL: missing $path" >&2; exit 1; }
done

mkdir -p "$OUT_DIR" .context/conservatism-audit/logs
echo "RUN: stem=$STEM reference=$REF_FASTA workers=$SLURM_CPUS_PER_TASK"

/usr/bin/time -v uv run kaleidoscope run \
  --sample "$STEM" \
  --predictions "$PREDICTIONS" \
  --spectrum-hdf "$SPECTRUM_HDF" \
  --ref-fasta "$REF_FASTA" \
  --gtf "$GTF" \
  --out-dir "$OUT_DIR" \
  --q-cutoff 0.01 \
  --n-workers "$SLURM_CPUS_PER_TASK"

echo "DONE: $STEM -> $OUT_DIR"
