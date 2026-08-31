#!/bin/bash
#SBATCH --job-name=mp_finalize
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

REPO="${REPO:?set REPO to a stable AlphaNovo checkout}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the prediction CSV directory}"
# Select exact-only output or fold the completed anchor-bag target and decoy sweeps.
# The submitter always exports this value so a resume cannot silently choose a mode.
RESCUE="${RESCUE:?set RESCUE to bags or none}"
# Shortest contiguous anchor a bag pattern must hold to count as a rescue rather than a
# coincidence. It decides what the figures count, so it is stated at submission and recorded
# in matches/anchor_bag/rescue_fdr.json beside the yield and entrapment of every other rung.
MIN_ANCHOR="${MIN_ANCHOR:-8}"
cd "$REPO"

CLI="uv run --no-sync python -m experiments.metaproteomics_explorations.cli"
$CLI merge     --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" --min-score 0.9 --min-length 9 --min-resolved 9
case "$RESCUE" in
    # 07_anchor_bag_fanout.sbatch must have run both arms; fold-bags fails on a missing one.
    bags) $CLI fold-bags --output-root "$OUTPUT_ROOT" --min-anchor "$MIN_ANCHOR" ;;
    none) echo "exact-only: no rescue layer folded" ;;
    *) echo "unknown RESCUE: $RESCUE (bags|none)" >&2; exit 1 ;;
esac
$CLI summarize --output-root "$OUTPUT_ROOT"
