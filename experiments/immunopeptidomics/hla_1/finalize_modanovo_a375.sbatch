#!/bin/bash
#SBATCH -J moda375fin
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
# Convert one gradient's Modanovo mztab output (grp*.mztab under $WORK/modanovo) into per-sample
# AlphaNovo-schema predictions under data/modanovo/<GRAD>/. Modanovo-only (Casanovo/InstaNovo+ have
# their own finalize) so the two do not race on shared output dirs. Env: REPO, DATA, GRAD, WORK.
set -euo pipefail
cd "$REPO"
SHARED=experiments/immunopeptidomics/shared
mkdir -p "$DATA/modanovo/$GRAD"
echo "=== modanovo -> $DATA/modanovo/$GRAD ==="
for mztab in "$WORK"/modanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$mztab" "$DATA/modanovo/$GRAD"
done
echo "MODANOVO FINALIZE $GRAD DONE $(date +%T)  files=$(ls "$DATA/modanovo/$GRAD"/*_predictions.csv 2>/dev/null | wc -l)"
