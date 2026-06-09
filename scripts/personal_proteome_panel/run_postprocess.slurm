#!/bin/bash
##############################################################################
## Post-processing: (A) per-sample somatic-only mutated FASTAs (population-AF
## germline filter), (B) merged somatic cohort FASTA, (C) per-sample UniProt-
## concatenated search DBs (canonical proteome + that sample's all-variant
## mutated peptides), (D) merged cohort search DB.
##
## Offline (the GenBank cache is already complete from Stage 2), runs on a
## compute node. Reads only from pool-mann-projects; writes only to
## pool-hartout.
##############################################################################
#SBATCH --job-name=ppp_post
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-hartout/alphanovo/wgs/logs/postproc_%j.out
#SBATCH --error=/fs/pool/pool-hartout/alphanovo/wgs/logs/postproc_%j.err

set -eo pipefail

PROJ=/fs/pool/pool-mann-projects
OUT=/fs/pool/pool-hartout/alphanovo/wgs
SD=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel/scripts/personal_proteome_panel
HEADERS=$PROJ/MaxZ/MoCaSeq/data/fasta_headers.txt
CACHE=$OUT/cache/genbank_cache
CANON=$PROJ/MaxZ/MoCaSeq/data/uniprotkb_human_AND_model_organism_9606_2025_05_13.fasta
AF=0.001
export PATH="$HOME/.local/bin:$PATH"
UV="$HOME/.local/bin/uv"
mkdir -p "$OUT/search_db"

echo "[$(date)] host=$(hostname)  canonical=$(grep -c '^>' "$CANON") entries"

echo "==================== Stage A: per-sample somatic (pop AF <= $AF) ===================="
while read -r s; do
	maf=$OUT/maf/$s.Tumor.Mutect2.vep.maf
	[ -s "$maf" ] || { echo "skip $s (no MAF)"; continue; }
	"$UV" run --no-project --with biopython --with pandas python "$SD/vcf_to_fasta.py" \
		-i "$maf" -o "$OUT/fasta/${s}_mutated_peptide_sequences.somatic.fasta" \
		--headers "$HEADERS" --cache-dir "$CACHE" --max-pop-af "$AF" 2>&1 | grep -vE '^  fetching'
done < "$OUT/samples.txt"

echo "==================== Stage B: merge somatic cohort ===================="
"$UV" run --no-project --with biopython python "$SD/merge_cohort_fasta.py" \
	--in-dir "$OUT/fasta" \
	--pattern '*_mutated_peptide_sequences.somatic.fasta' \
	--out "$OUT/cohort_mutated_peptide_sequences.somatic.fasta"

echo "==================== Stage C: per-sample search DBs (canonical + all-variant) ===================="
while read -r s; do
	mut=$OUT/fasta/${s}_mutated_peptide_sequences.fasta
	[ -s "$mut" ] || { echo "skip $s (no mutated FASTA)"; continue; }
	cat "$CANON" "$mut" > "$OUT/search_db/${s}_search_db.fasta"
	echo "$s search DB: $(grep -c '^>' "$OUT/search_db/${s}_search_db.fasta") entries"
done < "$OUT/samples.txt"

echo "==================== Stage D: merged cohort search DB ===================="
cat "$CANON" "$OUT/cohort_mutated_peptide_sequences.fasta" > "$OUT/cohort_search_db.fasta"
echo "cohort search DB: $(grep -c '^>' "$OUT/cohort_search_db.fasta") entries"

echo "[$(date)] postprocess done"
