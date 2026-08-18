#!/bin/bash
##############################################################################
## Stage 2: MAF -> mutated-protein FASTA (per sample) + merged cohort FASTA.
##
## Runs the faithful vcf_to_fasta.py generator. This stage needs NCBI Entrez
## (RefSeq transcript -> GenBank) so it MUST run on a login node, NOT in a
## SLURM job (compute nodes have no internet). The GenBank cache is shared
## across samples, so the fetch is done once and reused.
##
## Python 3 + Biopython come from an ephemeral uv env (the genomeseq conda env
## is Python 2). Reads MAFs from / writes FASTAs to pool-hartout only.
##############################################################################
set -euo pipefail

PROJ=/fs/pool/pool-mann-projects
OUT=/fs/pool/pool-hartout/alphanovo/wgs
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEADERS=$PROJ/MaxZ/MoCaSeq/data/fasta_headers.txt
CACHE=$OUT/cache/genbank_cache
mkdir -p "$OUT/fasta" "$CACHE"

while read -r sample; do
	maf=$OUT/maf/$sample.Tumor.Mutect2.vep.maf
	fa=$OUT/fasta/${sample}_mutated_peptide_sequences.fasta
	if [ ! -s "$maf" ]; then
		echo "skip $sample (no MAF yet)"
		continue
	fi
	echo "==================== $sample ===================="
	uv run --no-project --with biopython --with pandas python "$SD/vcf_to_fasta.py" \
		-i "$maf" -o "$fa" --headers "$HEADERS" --cache-dir "$CACHE"
done < "$OUT/samples.txt"

echo "==================== merge ===================="
uv run --no-project --with biopython python "$SD/merge_cohort_fasta.py" \
	--in-dir "$OUT/fasta" \
	--out "$OUT/cohort_mutated_peptide_sequences.fasta"
