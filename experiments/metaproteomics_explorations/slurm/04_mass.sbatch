#!/bin/bash
#SBATCH --job-name=mp_mass
#SBATCH --partition=p.hpcl94c
#SBATCH --output=logs/%x_%j.log
set -euo pipefail

# ONE mass-equivalence sweep, for one source against one arm (target or its size-matched
# shuffled decoy). Runs the repo's own matcher -- the same extend_fasta function the
# verification side uses to deny novelty -- so matching and denial share one equivalence
# relation. 04_submit_mass.sh fans the six (source, arm) sweeps out in parallel and sizes the
# microbial pair up, because that partition is three orders of magnitude larger.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations}"
PREDICTIONS_DIR="${PREDICTIONS_DIR:?set PREDICTIONS_DIR to the inference output directory}"
SOURCE="${SOURCE:?set SOURCE to microbial, human or contaminant}"
ARM="${ARM:?set ARM to target or decoy}"
cd "$REPO"

/usr/bin/time -v uv run --no-sync python -m experiments.metaproteomics_explorations.cli mass-sweep \
    --output-root "$OUTPUT_ROOT" --predictions-dir "$PREDICTIONS_DIR" \
    --source "$SOURCE" --arm "$ARM" \
    --min-score 0.9 --min-length 9 --min-resolved 9

OUT="$OUTPUT_ROOT/matches/mass/$SOURCE/$ARM/rescued_sample_0000.tsv"
test -f "$OUT" || { echo "no sweep output at $OUT" >&2; exit 1; }
echo "done $SOURCE/$ARM: $(($(wc -l < "$OUT") - 1)) mass-equivalent peptides"
