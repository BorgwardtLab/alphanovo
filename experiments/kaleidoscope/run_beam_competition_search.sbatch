#!/bin/bash
#SBATCH --job-name=kscope_beamsearch
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=.context/beam-competition/logs/%A_%a.out
#SBATCH --error=.context/beam-competition/logs/%A_%a.err

# Search one beam rank per array task, so each task hands the shipped pipeline exactly what it
# expects: one candidate per spectrum. Recombining the ten gives every candidate of a spectrum a
# target/decoy verdict, which is what deciding a winner between them requires.
#
# Reference is the same three-chromosome subset the 25 published runs used
# (.context/bag-seed-benchmark/subset), so accepted counts here are comparable to those.

set -euo pipefail
: "${STEM:?set STEM to the run basename}"
: "${SPLIT_ROOT:?set SPLIT_ROOT to the directory holding rank00..rank09}"

RANK=$(printf 'rank%02d' "${SLURM_ARRAY_TASK_ID}")
PREDICTIONS="${SPLIT_ROOT}/${RANK}/${STEM}_predictions.csv"
[[ -f "$PREDICTIONS" ]] || { echo "FATAL: missing $PREDICTIONS" >&2; exit 1; }

# The HDF must be the one inference read: kaleidoscope certifies the prediction population against
# the spectrum file's identity, and spec_idx only means the same thing within one file.
SPECTRUM_HDF="${SPECTRUM_HDF:-/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DDA/raw/hdf/${STEM}.hdf}"
[[ -f "$SPECTRUM_HDF" ]] || { echo "FATAL: missing $SPECTRUM_HDF" >&2; exit 1; }

REF_FASTA="$PWD/.context/bag-seed-benchmark/subset/reference.fa"
GTF="$PWD/.context/bag-seed-benchmark/subset/annotation.gtf"
OUT_DIR="$PWD/.context/beam-competition/runs/${STEM}/${RANK}"

[[ ! -e "$OUT_DIR" ]] || { echo "FATAL: immutable result path already exists: $OUT_DIR" >&2; exit 1; }
mkdir -p "${OUT_DIR%/*}" .context/beam-competition/logs
echo "RUN: rank=${SLURM_ARRAY_TASK_ID} stem=$STEM predictions=$PREDICTIONS"

uv run kaleidoscope run \
  --sample "$STEM" \
  --predictions "$PREDICTIONS" \
  --spectrum-hdf "$SPECTRUM_HDF" \
  --ref-fasta "$REF_FASTA" \
  --gtf "$GTF" \
  --out-dir "$OUT_DIR" \
  --q-cutoff 0.01 \
  --n-workers "$SLURM_CPUS_PER_TASK"

echo "DONE: $RANK -> $OUT_DIR"
