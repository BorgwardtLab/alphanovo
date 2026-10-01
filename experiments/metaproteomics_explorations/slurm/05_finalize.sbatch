#!/bin/bash
#SBATCH --job-name=mp_finalize
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping/logs/%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT to a stable experiment root}"
source "$REPO/experiments/metaproteomics_explorations/slurm/artifact_environment.sh"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
# Select the exact-only table or one/both completed descriptive rescue layers.
# The submitter always exports this value so a resume cannot silently choose a mode.
RESCUE="${RESCUE:?set RESCUE to none, bags, mass, or both}"
# Shortest contiguous anchor a bag pattern must hold to count as a rescue rather than a
# coincidence. It decides what the figures count, so it is stated at submission and recorded
# in matches/anchor_bag/rescue_fdr.json beside the yield and entrapment of every other rung.
MIN_ANCHOR="${MIN_ANCHOR:-8}"
cd "$REPO"

CLI="uv run --no-sync python -m experiments.metaproteomics_explorations.cli"
$CLI merge     --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" --min-score 0.9 --min-length 9 --min-resolved 9
case "$RESCUE" in
    none) echo "exact-only: no rescue layer folded" ;;
    bags)
        $CLI fold-bags --output-root "$OUTPUT_ROOT" --min-anchor "$MIN_ANCHOR"
        ;;
    mass)
        $CLI fold-mass --output-root "$OUTPUT_ROOT"
        ;;
    both)
        # Bags consume the exact residual first. Mass then consumes only what remains.
        $CLI fold-bags --output-root "$OUTPUT_ROOT" --min-anchor "$MIN_ANCHOR"
        $CLI fold-mass --output-root "$OUTPUT_ROOT"
        ;;
    *) echo "unknown RESCUE: $RESCUE (none|bags|mass|both)" >&2; exit 1 ;;
esac
$CLI summarize --output-root "$OUTPUT_ROOT"
