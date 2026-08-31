#!/bin/bash
#SBATCH --job-name=mp_finalize
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
# Which rescue layer sits on top of the exact match. Stated at submission, never defaulted:
# the roots differ only in this table, and an unexported value on a resume run must stop the
# stage rather than quietly folding the wrong layer set.
RESCUE="${RESCUE:?set RESCUE to mass, bags, both, or none}"
# Shortest contiguous anchor a bag pattern must hold to count as a rescue rather than a
# coincidence. It decides what the figures count, so it is stated at submission and recorded
# in matches/anchor_bag/rescue_fdr.json beside the yield and entrapment of every other rung.
MIN_ANCHOR="${MIN_ANCHOR:-8}"
cd "$REPO"

CLI="uv run --no-sync python -m experiments.metaproteomics_explorations.cli"
$CLI merge     --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" --min-score 0.9 --min-length 9 --min-resolved 9
case "$RESCUE" in
    # 04_mass.sbatch already ran the sweeps, so fold-mass here is the resume path.
    mass) $CLI fold-mass --output-root "$OUTPUT_ROOT" ;;
    # 07_anchor_bag_fanout.sbatch must have run both arms; fold-bags fails on a missing one.
    bags) $CLI fold-bags --output-root "$OUTPUT_ROOT" --min-anchor "$MIN_ANCHOR" ;;
    # Bags first, then mass composes on the residual: matched_by ranks exact > bag > mass.
    both) $CLI fold-bags --output-root "$OUTPUT_ROOT" --min-anchor "$MIN_ANCHOR"
          $CLI fold-mass --output-root "$OUTPUT_ROOT" ;;
    none) echo "exact-only: no rescue layer folded" ;;
    *) echo "unknown RESCUE: $RESCUE (mass|bags|both|none)" >&2; exit 1 ;;
esac
$CLI summarize --output-root "$OUTPUT_ROOT"
