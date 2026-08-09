#!/usr/bin/env bash
# Normalize the DepMap-Omics CCLE A375 genome-wide WGS VCF for Prism -var.
#
# The DepMap VCF is hg38/UCSC-style ("chr1", incl. alt/random/decoy contigs) and
# is a Mutect2 tumour-only call set (FILTER mixes PASS somatic, germline, PoN, and
# artefact flags). Prism's genome index is Ensembl-110 ("1", "MT"), so we:
#   1. keep PASS + germline records (the variants the A375 genome actually carries:
#      inherited germline + high-confidence acquired somatic; drop artefact flags);
#   2. rename UCSC contigs to Ensembl primary (chr1->1 ... chrX->X, chrM->MT);
#   3. restrict to the 25 primary contigs (drop alt/random/decoy scaffolds);
#   4. decompose multiallelics + left-align indels against the Ensembl primary
#      assembly, excluding REF-mismatch records (-c x) rather than failing.
# Output keeps a .vcf extension (Prism -var dispatches .var -> a parser that throws
# on VCF lines). QC the "Read N variants!" line in the Prism log at run time.
#
# Usage: normalize_wgs_vcf.sh <output.vcf>
set -euo pipefail
SRC="${PRISM_WGS_SRC:-/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/a375_depmap_wgs.vcf.gz}"
REF="${PRISM_REF_FASTA:-/fs/pool/pool-hartout/alphanovo/tools/genome/homo_sapiens.110.fasta}"
OUT="${1:?output .vcf path}"

if ! type module >/dev/null 2>&1; then
  source /etc/profile.d/modules.sh 2>/dev/null \
    || source /mpcdf/soft/SLE_15/packages/x86_64/Modules/5.4.0/init/bash 2>/dev/null || true
fi
command -v bcftools >/dev/null 2>&1 || module load "${PRISM_BCFTOOLS_MODULE:-bcftools/1.23}" 2>/dev/null || true
command -v samtools >/dev/null 2>&1 || module load "${PRISM_SAMTOOLS_MODULE:-samtools/1.23}" 2>/dev/null || true
command -v bcftools >/dev/null 2>&1 || { echo "bcftools not available (module load bcftools?)" >&2; exit 1; }
command -v samtools >/dev/null 2>&1 || { echo "samtools not available (module load samtools?)" >&2; exit 1; }

[ -f "$REF.fai" ] || samtools faidx "$REF"
mkdir -p "$(dirname "$OUT")"

MAP="$(mktemp)"
trap 'rm -f "$MAP"' EXIT
{ for i in $(seq 1 22); do printf 'chr%s\t%s\n' "$i" "$i"; done
  printf 'chrX\tX\nchrY\tY\nchrM\tMT\n'; } > "$MAP"
PRIMARY="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,X,Y,MT"

bcftools view -f PASS,germline "$SRC" \
  | bcftools annotate --rename-chrs "$MAP" \
  | bcftools view -t "$PRIMARY" \
  | bcftools norm -m- -f "$REF" -c x -Ov -o "$OUT"

echo "PASS+germline input: $(bcftools view -f PASS,germline -H "$SRC" | wc -l) | normalized output: $(grep -vc '^#' "$OUT")"
