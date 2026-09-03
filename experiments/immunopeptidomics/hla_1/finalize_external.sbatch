#!/bin/bash
#SBATCH --job-name=extfin
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/extfin_%j.out

# Adapt one external-inference campaign's raw output into per-model prediction CSVs.
#
# $SET picks the campaign, and the two are treated differently on purpose:
#
#   unidentified  spectra of the SEARCHED raws that the search left unidentified. These feed the
#                 beyond-the-search panel, so the novel-peptide table is re-staged and the whole
#                 NetMHCpan -> predictors -> figure chain is submitted behind it.
#   unsearched    spectra of the 20 raws nobody searched. Adapt and count only. They must NOT enter the
#                 beyond-the-search panel: the search never processed these runs, so nothing in them was
#                 "missed", and `denovo_spectra.novel_on_unidentified` already restricts to GT raw files.
#
# Predictions land in `predictions_<model>_{unid,unsearched}/`, never overwriting `predictions_<model>/`:
# the labelled set defines the denominators of every committed eval.
#
#   sbatch --export=ALL,SET=unsearched experiments/immunopeptidomics/hla_1/finalize_external.sbatch
set -euo pipefail
cd "${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline}"

SET="${SET:-unidentified}"
SHARED=experiments/immunopeptidomics/shared
HLA1=experiments/immunopeptidomics/hla_1
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
case "$SET" in
  unidentified) WORK=$BENCH/unid;       MGF=$BENCH/mgf_unidentified; SUFFIX=unid ;;
  unsearched)   WORK=$BENCH/unsearched; MGF=$BENCH/mgf_unsearched;   SUFFIX=unsearched ;;
  *) echo "SET must be 'unidentified' or 'unsearched', got '$SET'" >&2; exit 1 ;;
esac
echo "=== adapt ($SET) ==="

for m in casanovo instanovoplus modanovo primenovo; do
  rm -rf "$BENCH/predictions_${m}_${SUFFIX}"
  mkdir -p "$BENCH/predictions_${m}_${SUFFIX}"
done
for f in "$WORK"/casanovo/grp*.mztab; do
  [ -s "$f" ] && uv run python "$SHARED/external_to_predictions.py" casanovo "$f" "$MGF" "$BENCH/predictions_casanovo_${SUFFIX}"
done
for f in "$WORK"/instanovo/grp*.csv; do
  [ -s "$f" ] && uv run python "$SHARED/external_to_predictions.py" instanovo "$f" "$MGF" \
    "$BENCH/predictions_instanovoplus_${SUFFIX}" instanovoplus_predictions instanovoplus_prediction_log_probability list
done
for f in "$WORK"/modanovo/grp*.mztab; do
  [ -s "$f" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$f" "$BENCH/predictions_modanovo_${SUFFIX}"
done
for f in "$WORK"/primenovo/*.tsv; do
  [ -s "$f" ] && uv run python "$SHARED/external_to_predictions.py" primenovo "$f" "$BENCH/predictions_primenovo_${SUFFIX}" \
    "$(basename "$f" .tsv)"
done

echo "=== per-model coverage ($SET) ==="
for m in casanovo instanovoplus modanovo primenovo; do
  n=$(cat "$BENCH/predictions_${m}_${SUFFIX}"/*_predictions.csv 2>/dev/null | wc -l || echo 0)
  echo "  $m: $n prediction rows in predictions_${m}_${SUFFIX}"
done

if [ "$SET" = "unsearched" ]; then
  echo "unsearched campaign: adapt-only by design, nothing chained (no ground truth to score against)"
  echo "EXTERNAL FINALIZE DONE $(date +%T)"
  exit 0
fi

echo "=== stage novel peptides (all models) ==="
uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders stage

echo "=== NetMHCpan-EL on the new novel peptides ==="
np=$(sbatch --parsable "$HLA1/hla1_novel_binders.sbatch")
merge=$(sbatch --parsable --dependency=afterok:"$np" -J nvbmerge -p p.hpcl94c -c 4 --mem=32G -t 01:00:00 \
  -o logs/nvbmerge_%j.out --wrap "cd $PWD && uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders merge")
pred=$(sbatch --parsable --dependency=afterok:"$merge" "$HLA1/hla1_novel_predictors.sbatch")
fin=$(sbatch --parsable --dependency=afterany:"$pred" "$HLA1/hla1_novel_predictors_finalize.sbatch")
# The figure reads `novel_predictors.parquet`, which `merge` writes -- NOT `novel_all.parquet` from assemble.
# Hanging the render off `merge` therefore gets the beyond-search panel out as soon as its real dependency is
# satisfied, and keeps it alive when the (unrelated) robustness predictors of steps 5-6 fail or time out.
fig=$(sbatch --parsable --dependency=afterok:"$merge" -J nvbfig -p p.hpcl94c -c 8 --mem=32G -t 02:00:00 \
  -o logs/nvbfig_%j.out \
  --wrap "cd $PWD && uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall")

echo "chained: netmhcpan=$np merge=$merge figure=$fig predictors=$pred assemble=$fin"
echo "EXTERNAL FINALIZE DONE $(date +%T)"
