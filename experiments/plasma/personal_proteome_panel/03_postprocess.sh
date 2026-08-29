#!/usr/bin/env bash
set -euo pipefail

: "${OUT_ROOT:?Submitit launcher must set OUT_ROOT}"
: "${MANIFEST:?Submitit launcher must set MANIFEST}"
: "${HEADERS:?Submitit launcher must set HEADERS}"
: "${CANONICAL_FASTA:?Submitit launcher must set CANONICAL_FASTA}"
: "${UV:?Submitit launcher must set UV}"
: "${SLURM_JOB_ID:?Submitit must provide SLURM_JOB_ID}"

SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGING_ROOT="$OUT_ROOT/staging"
PUBLICATION_ROOT="$OUT_ROOT/publications"
CACHE="$OUT_ROOT/cache/genbank_cache"
MAX_POP_AF="${MAX_POP_AF:-0.001}"
STAGE="$STAGING_ROOT/postprocess-$SLURM_JOB_ID"

mkdir -p "$STAGING_ROOT" "$PUBLICATION_ROOT/fasta" "$PUBLICATION_ROOT/search_db"
mkdir "$STAGE"
mkdir "$STAGE/somatic" "$STAGE/search_db"
trap 'rm -rf -- "$STAGE"' EXIT

while IFS= read -r sample; do
	[ -n "$sample" ] || continue
	maf="$PUBLICATION_ROOT/maf/$sample.Tumor.Mutect2.vep.maf"
	somatic="$STAGE/somatic/${sample}_mutated_peptide_sequences.somatic.fasta"
	[ -s "$maf" ] || { echo "missing required MAF for $sample: $maf" >&2; exit 1; }
	"$UV" run --no-project --with biopython --with pandas --with typer --with loguru \
		python "$SD/vcf_to_fasta.py" \
		--input-file "$maf" \
		--output-file "$somatic" \
		--headers "$HEADERS" \
		--cache-dir "$CACHE" \
		--max-pop-af "$MAX_POP_AF"
	[ -s "$somatic" ] || { echo "empty somatic FASTA for $sample: $somatic" >&2; exit 1; }
done < "$MANIFEST"

somatic_cohort="$STAGE/cohort_mutated_peptide_sequences.somatic.fasta"
"$UV" run --no-project --with biopython --with typer --with loguru \
	python "$SD/merge_cohort_fasta.py" \
	--in-dir "$STAGE/somatic" \
	--manifest "$MANIFEST" \
	--pattern '*_mutated_peptide_sequences.somatic.fasta' \
	--out "$somatic_cohort"

while IFS= read -r sample; do
	[ -n "$sample" ] || continue
	mutated="$PUBLICATION_ROOT/fasta/${sample}_mutated_peptide_sequences.fasta"
	search_db="$STAGE/search_db/${sample}_search_db.fasta"
	[ -s "$mutated" ] || { echo "missing required mutated FASTA for $sample: $mutated" >&2; exit 1; }
	cat "$CANONICAL_FASTA" "$mutated" > "$search_db"
	[ -s "$search_db" ] || { echo "empty search database for $sample: $search_db" >&2; exit 1; }
done < "$MANIFEST"

cohort_mutated="$PUBLICATION_ROOT/cohort_mutated_peptide_sequences.fasta"
cohort_search_db="$STAGE/cohort_search_db.fasta"
[ -s "$cohort_mutated" ] || { echo "missing cohort mutated FASTA: $cohort_mutated" >&2; exit 1; }
cat "$CANONICAL_FASTA" "$cohort_mutated" > "$cohort_search_db"
[ -s "$cohort_search_db" ] || { echo "empty cohort search database" >&2; exit 1; }

while IFS= read -r sample; do
	[ -n "$sample" ] || continue
	mv -f -- "$STAGE/somatic/${sample}_mutated_peptide_sequences.somatic.fasta" \
		"$PUBLICATION_ROOT/fasta/${sample}_mutated_peptide_sequences.somatic.fasta"
	mv -f -- "$STAGE/search_db/${sample}_search_db.fasta" \
		"$PUBLICATION_ROOT/search_db/${sample}_search_db.fasta"
done < "$MANIFEST"
mv -f -- "$somatic_cohort" "$PUBLICATION_ROOT/cohort_mutated_peptide_sequences.somatic.fasta"
mv -f -- "$cohort_search_db" "$PUBLICATION_ROOT/cohort_search_db.fasta"
