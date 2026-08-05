#!/bin/bash
#SBATCH --job-name=kaleidoscope
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/kaleidoscope_%x_%A_%a.out

# One sample per task, one process, one local fork pool. The search is roughly one core-hour
# per sample, so a task is not resumable by design: a failed sample is simply resubmitted.

set -euo pipefail
: "${MANIFEST:?set MANIFEST to the eight-column Kaleidoscope input TSV}"
: "${REF_FASTA:?set REF_FASTA to the reference genome FASTA}"
: "${GTF:?set GTF to the annotation GTF}"

SAMPLE_INDEX=${SAMPLE_INDEX:-${SLURM_ARRAY_TASK_ID:-}}
if [[ -z "$SAMPLE_INDEX" ]]; then
  echo "Set SAMPLE_INDEX or submit this script with --array=1-N" >&2
  exit 1
fi

OUT_ROOT=${OUT_ROOT:-results_kaleidoscope}
row_number=$((SAMPLE_INDEX + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for sample index ${SAMPLE_INDEX}" >&2
  exit 1
fi
IFS=$'\t' read -r SAMPLE PRED HDF SOMATIC GERMLINE AIRR DONOR VARIANT_SAMPLE <<< "$row"
if [[ -z "$SAMPLE" || -z "$PRED" || -z "$HDF" ]]; then
  echo "Manifest row ${SAMPLE_INDEX} must provide sample, predictions, and spectrum_hdf" >&2
  exit 1
fi

VARIANT_ARGS=()
if [[ -n "$SOMATIC" && "$SOMATIC" != "-" ]]; then
  if [[ -z "$VARIANT_SAMPLE" || "$VARIANT_SAMPLE" == "-" ]]; then
    echo "Somatic variants require a variant-source sample identity" >&2
    exit 1
  fi
  VARIANT_ARGS=(--somatic-vcf "$SOMATIC" --variant-sample "$VARIANT_SAMPLE")
  if [[ -n "$GERMLINE" && "$GERMLINE" != "-" ]]; then
    VARIANT_ARGS+=(--germline-candidate-vcf "$GERMLINE")
  fi
elif [[ -n "$GERMLINE" && "$GERMLINE" != "-" ]]; then
  echo "Germline candidates require a somatic VCF" >&2
  exit 1
fi
AIRR_ARGS=()
if [[ -n "$AIRR" && "$AIRR" != "-" ]]; then
  AIRR_ARGS=(--ig-airr "$AIRR")
fi

uv run kaleidoscope run \
  --sample "$SAMPLE" \
  --predictions "$PRED" \
  --spectrum-hdf "$HDF" \
  --ref-fasta "$REF_FASTA" \
  --gtf "$GTF" \
  "${VARIANT_ARGS[@]}" \
  "${AIRR_ARGS[@]}" \
  --out-dir "$OUT_ROOT/$SAMPLE" \
  --window-size "${WINDOW_SIZE:-375000}" \
  --q-cutoff "${Q_CUTOFF:-0.01}" \
  --bag-min-seed "${BAG_MIN_SEED:-6}"
