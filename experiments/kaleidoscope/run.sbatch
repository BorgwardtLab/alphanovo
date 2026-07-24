#!/bin/bash
#SBATCH --job-name=kaleidoscope
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=logs/kaleidoscope_%A_%a.out

# The pipeline parallelizes within and across chromosomes over a copy-on-write fork pool;
# it auto-detects $SLURM_CPUS_PER_TASK workers. Override --partition / --cpus-per-task to
# scale to whatever hardware is free (the reference is shared read-only, so memory is roughly
# constant in the worker count: ~ref + GTF + a small per-worker window working set).

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit with --array=1-N}"
: "${MANIFEST:?set MANIFEST to a TSV with sample, predictions, mutect2_vcf, manta_vcf, and optional ig_airr columns}"
: "${REF_FASTA:?set REF_FASTA to the reference genome FASTA}"
: "${GTF:?set GTF to the annotation GTF}"

OUT_ROOT=${OUT_ROOT:-results_kaleidoscope}
row_number=$((SLURM_ARRAY_TASK_ID + 1))
row=$(awk -F '\t' -v row="$row_number" 'NR == row { print; exit }' "$MANIFEST")
if [[ -z "$row" ]]; then
  echo "No manifest row for array task ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi
IFS=$'\t' read -r SAMPLE PRED MUT MANTA AIRR <<< "$row"
if [[ -z "$SAMPLE" || -z "$PRED" ]]; then
  echo "Manifest row ${SLURM_ARRAY_TASK_ID} must provide sample and predictions" >&2
  exit 1
fi

EMPTY_VCF=
cleanup() {
  [[ -z "$EMPTY_VCF" ]] || rm -f "$EMPTY_VCF"
}
trap cleanup EXIT
if [[ -z "$MUT" || "$MUT" == "-" ]]; then
  EMPTY_VCF=$(mktemp --suffix=.vcf)
  printf '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' > "$EMPTY_VCF"
  MUT=$EMPTY_VCF
fi

MANTA_ARGS=()
if [[ -n "$MANTA" && "$MANTA" != "-" ]]; then
  MANTA_ARGS=(--manta-vcf "$MANTA")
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
  --mutect2-vcf "$MUT" \
  "${MANTA_ARGS[@]}" \
  "${AIRR_ARGS[@]}" \
  --out-dir "$OUT_ROOT/$SAMPLE" \
  --q-cutoff "${Q_CUTOFF:-0.01}" \
  --bag-min-seed "${BAG_MIN_SEED:-6}"
