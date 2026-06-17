#!/usr/bin/env bash
# Normalize the A375 Mutect2 VCF for Prism -var: PASS-only, decompose multiallelics,
# left-align indels against the Ensembl-110 primary assembly. Keep a .vcf extension
# (Prism's -var dispatches .var -> a parser that throws on VCF lines). Contigs are
# already Ensembl-style ("1", not "chr1"), so no renaming is needed; variants on p14
# patch scaffolds absent from the Ensembl primary assembly are dropped by Prism's
# REF-match check (QC the "Read N variants!" line at run time).
#
# Usage: normalize_vcf.sh <output.vcf>
set -euo pipefail
SRC=/fs/pool/pool-mann-projects/MaxZ/WES/A375/results/Mutect2/A375.Tumor.Mutect2.vcf
REF="${PRISM_REF_FASTA:-/fs/pool/pool-hartout/alphanovo/tools/genome/homo_sapiens.110.fasta}"
OUT="${1:?output .vcf path}"
command -v bcftools >/dev/null || { echo "bcftools not found (module load bcftools?)" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
bcftools view -f PASS "$SRC" | bcftools norm -m- -f "$REF" -Ov -o "$OUT"
echo "input PASS records: $(bcftools view -f PASS -H "$SRC" | wc -l) | normalized records: $(grep -vc '^#' "$OUT")"
