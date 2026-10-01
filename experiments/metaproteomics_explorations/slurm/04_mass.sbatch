#!/bin/bash
#SBATCH --job-name=mp_mass
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=1
#SBATCH --mem=18G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

# One source/arm sweep. Hyde exposes two hardware threads for each requested core; keep
# native matcher/library thread pools within that allocation.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
SOURCE="${SOURCE:?set SOURCE to microbial, human, or contaminant}"
ARM="${ARM:?set ARM to target or decoy}"
MATCHER_THREADS="${MATCHER_THREADS:-$((SLURM_CPUS_PER_TASK * 2))}"
export OMP_NUM_THREADS="$MATCHER_THREADS"
export OPENBLAS_NUM_THREADS="$MATCHER_THREADS"
export MKL_NUM_THREADS="$MATCHER_THREADS"
export NUMEXPR_NUM_THREADS="$MATCHER_THREADS"
export RAYON_NUM_THREADS="$MATCHER_THREADS"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.cli mass-sweep \
    --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" \
    --source "$SOURCE" --arm "$ARM" \
    --min-score 0.9 --min-length 9 --min-resolved 9

OUT="$OUTPUT_ROOT/matches/mass/$SOURCE/$ARM/rescued_sample_0000.tsv"
COMPLETE="$OUTPUT_ROOT/matches/mass/$SOURCE/$ARM/COMPLETE.json"
test -f "$OUT" || { echo "no sweep output at $OUT" >&2; exit 1; }
test -f "$COMPLETE" || { echo "no sweep completion manifest at $COMPLETE" >&2; exit 1; }
echo "done $SOURCE/$ARM: $(($(wc -l < "$OUT") - 1)) mass-equivalent peptides"
