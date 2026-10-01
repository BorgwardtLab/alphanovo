#!/bin/bash -l
#SBATCH --job-name=mp_attribution_scan
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%A_%a.log
set -euo pipefail

# One reference file (or chunk) per array task: FILELIST names one FASTA per line, LABEL the
# reference the hit tables collect under, DEAMIDATION=1 adds the deamidated-spelling family.
REPO="${REPO:?set REPO to a stable AlphaNovo checkout, not a feature worktree}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
FILELIST="${FILELIST:?set FILELIST to a text file with one reference FASTA per line}"
LABEL="${LABEL:?set LABEL to the reference name}"
DEAMIDATION="${DEAMIDATION:-0}"
: "${SLURM_ARRAY_TASK_ID:?submit with --array=0-$(( $(wc -l < "$FILELIST") - 1 ))}"
FASTA=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$FILELIST")
test -n "$FASTA" || { echo "no file at index $SLURM_ARRAY_TASK_ID in $FILELIST" >&2; exit 1; }
case "$DEAMIDATION" in
  0) FLAG="--no-deamidation" ;;
  1) FLAG="--deamidation" ;;
  *) echo "DEAMIDATION must be 0 or 1, got $DEAMIDATION" >&2; exit 2 ;;
esac

cd "$REPO"
uv run --no-sync python -m experiments.metaproteomics_explorations.attribution scan \
  --fasta "$FASTA" --label "$LABEL" --output-root "$OUTPUT_ROOT" "$FLAG"
