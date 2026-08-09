#!/bin/bash
# Normalize the P1044 per-patient Mutect2 VCFs for legacy Prism -var (paired plasma cohort).
# The tumor-only calls include germline variants. Restrict records to contigs in the
# Ensembl-110 FASTA before left-alignment because Mutect2 also emits scaffolds absent
# from that reference.
# Submit: sbatch --array=0-17 normalize_plasma_wgs.sbatch
#SBATCH --job-name=norm_wgs
#SBATCH --partition=p.hpcl94c,p.hpcl93
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/normwgs_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/logs/normwgs_%A_%a.err
set -euo pipefail
SAMPLES=(s01 s02 s03 s05 s06 s07 s08 s09 s10 s11 s12 s13 s14 s15 s16 s17 s18 s19)
s=${SAMPLES[$SLURM_ARRAY_TASK_ID]}
SRC=/fs/pool/pool-mann-projects/MaxZ/WGS/WGS_cohort/$s/results/Mutect2/$s.Tumor.Mutect2.vcf
REF=/fs/pool/pool-hartout/alphanovo/tools/genome/homo_sapiens.110.fasta
OUT=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/plasma_lab_wgs/$s.normalized.vcf
mkdir -p "$(dirname "$OUT")"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh 2>/dev/null || true; fi
command -v bcftools >/dev/null 2>&1 || module load bcftools/1.23 2>/dev/null || true
[ -s "$SRC" ] || { echo "missing $SRC" >&2; exit 1; }
TMP="$OUT.tmp.${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
trap 'rm -f "$TMP"' EXIT
bcftools view -f PASS "$SRC" \
  | awk -F'\t' 'BEGIN { OFS=FS } NR==FNR { keep[$1]=1; next } /^#/ || ($1 in keep)' "$REF.fai" - \
  | bcftools norm -m- -f "$REF" -c x -Ov \
  | awk -F'\t' '/^#/ || NF >= 8' > "$TMP"
[ -s "$TMP" ] || { echo "normalization produced no output for $s" >&2; exit 1; }
mv "$TMP" "$OUT"
trap - EXIT
echo "$s normalized: $(grep -vc '^#' "$OUT") records"
