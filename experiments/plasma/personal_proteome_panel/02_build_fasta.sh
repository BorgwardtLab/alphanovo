#!/usr/bin/env bash
set -euo pipefail

: "${OUT_ROOT:?Submitit launcher must set OUT_ROOT}"
: "${MANIFEST:?Submitit launcher must set MANIFEST}"
: "${HEADERS:?Submitit launcher must set HEADERS}"
: "${UV:?Submitit launcher must set UV}"
: "${SLURM_JOB_ID:?Submitit must provide SLURM_JOB_ID}"

SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGING_ROOT="$OUT_ROOT/staging"
PUBLICATION_ROOT="$OUT_ROOT/publications"
CACHE="$OUT_ROOT/cache/genbank_cache"
STAGE="$STAGING_ROOT/fasta-$SLURM_JOB_ID"

mkdir -p "$STAGING_ROOT" "$PUBLICATION_ROOT/fasta" "$CACHE"
mkdir "$STAGE"
trap 'rm -rf -- "$STAGE"' EXIT

while IFS= read -r sample; do
	[ -n "$sample" ] || continue
	maf="$PUBLICATION_ROOT/maf/$sample.Tumor.Mutect2.vep.maf"
	fasta="$STAGE/${sample}_mutated_peptide_sequences.fasta"
	[ -s "$maf" ] || { echo "missing required MAF for $sample: $maf" >&2; exit 1; }
	"$UV" run --no-project --with biopython --with pandas --with typer --with loguru \
		python "$SD/vcf_to_fasta.py" \
		--input-file "$maf" \
		--output-file "$fasta" \
		--headers "$HEADERS" \
		--cache-dir "$CACHE"
	[ -s "$fasta" ] || { echo "empty FASTA for $sample: $fasta" >&2; exit 1; }
done < "$MANIFEST"

cohort="$STAGE/cohort_mutated_peptide_sequences.fasta"
"$UV" run --no-project --with biopython --with typer --with loguru \
	python "$SD/merge_cohort_fasta.py" \
	--in-dir "$STAGE" \
	--manifest "$MANIFEST" \
	--out "$cohort"

while IFS= read -r sample; do
	[ -n "$sample" ] || continue
	mv -f -- "$STAGE/${sample}_mutated_peptide_sequences.fasta" \
		"$PUBLICATION_ROOT/fasta/${sample}_mutated_peptide_sequences.fasta"
done < "$MANIFEST"
mv -f -- "$cohort" "$PUBLICATION_ROOT/cohort_mutated_peptide_sequences.fasta"
