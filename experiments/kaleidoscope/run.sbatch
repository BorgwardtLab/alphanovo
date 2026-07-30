#!/bin/bash
#SBATCH --job-name=kaleidoscope
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/kaleidoscope_%A_%a.out

# The pipeline parallelizes within and across chromosomes over a copy-on-write fork pool;
# it auto-detects $SLURM_CPUS_PER_TASK workers. Override --partition / --cpus-per-task to
# scale to whatever hardware is free (the reference is shared read-only, so memory is roughly
# constant in the worker count: ~ref + GTF + a small per-worker window working set).

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with --array=1-N}"
: "${MANIFEST:?set MANIFEST to sample, predictions, mutect2_vcf, ig_airr, optional donor, variant_preparation, and variant_sample TSV columns}"
: "${REF_FASTA:?set REF_FASTA to the reference genome FASTA}"
: "${GTF:?set GTF to the annotation GTF}"

OUT_ROOT=${OUT_ROOT:-results_kaleidoscope}
row_number=$((SLURM_ARRAY_TASK_ID + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for array task ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
IFS=$'\t' read -r SAMPLE PRED MUT AIRR DONOR VARIANT_PREPARATION VARIANT_SAMPLE <<< "$row"
if [[ -z "$SAMPLE" || -z "$PRED" ]]; then
  echo "Manifest row ${SLURM_ARRAY_TASK_ID} must provide sample and predictions" >&2
  exit 1
fi
if [[ -n "$VARIANT_PREPARATION" && "$VARIANT_PREPARATION" != "-" && ! -s "$VARIANT_PREPARATION" ]]; then
  echo "Variant preparation marker is missing or empty: ${VARIANT_PREPARATION}" >&2
  exit 1
fi
if [[ -n "$MUT" && "$MUT" != "-" && ( -z "$VARIANT_PREPARATION" || "$VARIANT_PREPARATION" == "-" ) ]]; then
  echo "Small-variant input requires a preparation marker" >&2
  exit 1
fi
if [[ ( -z "$MUT" || "$MUT" == "-" ) && -n "$VARIANT_PREPARATION" && "$VARIANT_PREPARATION" != "-" ]]; then
  echo "Variant preparation marker requires a small-variant input" >&2
  exit 1
fi

MUT_ARGS=()
if [[ -n "$MUT" && "$MUT" != "-" ]]; then
  MUT_ARGS=(--mutect2-vcf "$MUT")
fi
PREPARATION_ARGS=()
if [[ -n "$VARIANT_PREPARATION" && "$VARIANT_PREPARATION" != "-" ]]; then
  if [[ -z "$VARIANT_SAMPLE" || "$VARIANT_SAMPLE" == "-" ]]; then
    echo "Prepared variants require an explicit variant-source sample identity" >&2
    exit 1
  fi
  PREPARATION_ARGS=(--variant-preparation "$VARIANT_PREPARATION" --variant-sample "$VARIANT_SAMPLE")
fi
AIRR_ARGS=()
if [[ -n "$AIRR" && "$AIRR" != "-" ]]; then
  AIRR_ARGS=(--ig-airr "$AIRR")
fi

uv run kaleidoscope run \
  --sample "$SAMPLE" \
  --predictions "$PRED" \
  --ref-fasta "$REF_FASTA" \
  --gtf "$GTF" \
  "${MUT_ARGS[@]}" \
  "${PREPARATION_ARGS[@]}" \
  "${AIRR_ARGS[@]}" \
  --out-dir "$OUT_ROOT/$SAMPLE" \
  --q-cutoff "${Q_CUTOFF:-0.01}" \
  --bag-min-seed "${BAG_MIN_SEED:-6}"
