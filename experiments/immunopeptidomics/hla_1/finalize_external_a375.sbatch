#!/bin/bash
#SBATCH -J a375fin
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
# Convert one gradient's Casanovo/InstaNovo/Modanovo raw output (grp*.mztab / grp*.csv staged under
# $WORK) into per-sample AlphaNovo-schema predictions under data/{casanovo,modanovo,instanovoplus}/<GRAD>/,
# which the hla_1 binder pipeline (run_binder_curve.py, AlphaNovo loader) consumes unchanged.
# Env: REPO, DATA, GRAD, WORK, MGF_DIR. Only InstaNovo+ is taken from the InstaNovo CSV (base InstaNovo
# already exists for A375); Casanovo and Modanovo are new.
set -euo pipefail
cd "$REPO"
SHARED=experiments/immunopeptidomics/shared

mkdir -p "$DATA/casanovo/$GRAD" "$DATA/modanovo/$GRAD" "$DATA/instanovoplus/$GRAD"

echo "=== casanovo -> $DATA/casanovo/$GRAD ==="
for mztab in "$WORK"/casanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" casanovo "$mztab" "$MGF_DIR" "$DATA/casanovo/$GRAD"
done

echo "=== instanovoplus -> $DATA/instanovoplus/$GRAD ==="
for csv in "$WORK"/instanovo/grp*.csv; do
  [ -s "$csv" ] && uv run python "$SHARED/external_to_predictions.py" instanovo "$csv" "$MGF_DIR" "$DATA/instanovoplus/$GRAD" \
      instanovoplus_predictions instanovoplus_prediction_log_probability list
done

echo "=== modanovo -> $DATA/modanovo/$GRAD ==="
for mztab in "$WORK"/modanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$mztab" "$DATA/modanovo/$GRAD"
done

# Fail loudly if a model had staged inference output but produced zero predictions (the silent-no-op
# gap that masked the 3ms failure): a present-but-unconverted staging dir is a real error, not "done".
fail=0
check() {  # <staging_glob> <pred_dir> <name>
  if compgen -G "$1" > /dev/null && [ "$(ls "$2"/*_predictions.csv 2>/dev/null | wc -l)" -eq 0 ]; then
    echo "ERROR: $3 has staged output ($1) but 0 predictions in $2" >&2; fail=1
  fi
}
check "$WORK/casanovo/grp*.mztab"   "$DATA/casanovo/$GRAD"      casanovo
check "$WORK/instanovo/grp*.csv"    "$DATA/instanovoplus/$GRAD" instanovoplus
check "$WORK/modanovo/grp*.mztab"   "$DATA/modanovo/$GRAD"      modanovo
[ "$fail" -eq 0 ] || exit 1
echo "FINALIZE $GRAD DONE $(date +%T)"
