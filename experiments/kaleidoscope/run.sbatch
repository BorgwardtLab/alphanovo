#!/bin/bash
#SBATCH --job-name=kaleidoscope
#SBATCH --partition=p.hpcl94c,p.hpcl93,p.hpcl8
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kaleidoscope_%A_%a.out

# The pipeline parallelizes within and across chromosomes over a copy-on-write fork pool;
# it auto-detects $SLURM_CPUS_PER_TASK workers. Override --partition / --cpus-per-task to
# scale to whatever hardware is free (the reference is shared read-only, so memory is roughly
# constant in the worker count: ~ref + GTF + a small per-worker window working set).

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with --array=1-N}"
: "${MANIFEST:?set MANIFEST to the eight-column Kaleidoscope input TSV}"
: "${REF_FASTA:?set REF_FASTA to the reference genome FASTA}"
: "${GTF:?set GTF to the annotation GTF}"

OUT_ROOT=${OUT_ROOT:-results_kaleidoscope}
row_number=$((SLURM_ARRAY_TASK_ID + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for array task ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
IFS=$'\t' read -r SAMPLE PRED HDF SOMATIC GERMLINE AIRR DONOR VARIANT_SAMPLE <<< "$row"
if [[ -z "$SAMPLE" || -z "$PRED" || -z "$HDF" ]]; then
  echo "Manifest row ${SLURM_ARRAY_TASK_ID} must provide sample, predictions, and spectrum_hdf" >&2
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
  --q-cutoff "${Q_CUTOFF:-0.01}" \
  --bag-min-seed "${BAG_MIN_SEED:-6}"
