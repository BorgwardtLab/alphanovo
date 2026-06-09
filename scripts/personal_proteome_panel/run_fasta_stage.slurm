#!/bin/bash
##############################################################################
## Stage 2 (SLURM): MAF -> per-sample mutated-protein FASTA + merged cohort
## FASTA. Runs on a compute node (compute nodes have internet here, so the
## NCBI Entrez fetch in vcf_to_fasta.py works). Serial over the 18 samples so
## the shared GenBank cache is populated race-free (the fetch is batched and
## fast). Python 3 + Biopython come from an ephemeral uv env (cache is warm in
## shared $HOME). Reads MAFs from / writes FASTAs to pool-hartout only.
##############################################################################
#SBATCH --job-name=ppp_fasta
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-hartout/alphanovo/wgs/logs/fasta_%j.out
#SBATCH --error=/fs/pool/pool-hartout/alphanovo/wgs/logs/fasta_%j.err

set -eo pipefail

PROJ=/fs/pool/pool-mann-projects
OUT=/fs/pool/pool-hartout/alphanovo/wgs
SD=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel/scripts/personal_proteome_panel
HEADERS=$PROJ/MaxZ/MoCaSeq/data/fasta_headers.txt
CACHE=$OUT/cache/genbank_cache
export PATH="$HOME/.local/bin:$PATH"
export UV="$HOME/.local/bin/uv"
mkdir -p "$OUT/fasta" "$CACHE"

echo "[$(date)] host=$(hostname)"
# Fail fast if this compute node cannot reach NCBI.
if ! curl -sS -m 15 "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi" >/dev/null; then
	echo "ERROR: no NCBI connectivity from $(hostname)"; exit 1
fi
echo "NCBI reachable from compute node."

while read -r sample; do
	maf=$OUT/maf/$sample.Tumor.Mutect2.vep.maf
	fa=$OUT/fasta/${sample}_mutated_peptide_sequences.fasta
	if [ ! -s "$maf" ]; then
		echo "skip $sample (no MAF)"; continue
	fi
	echo "==================== $sample ===================="
	"$UV" run --no-project --with biopython --with pandas python "$SD/vcf_to_fasta.py" \
		-i "$maf" -o "$fa" --headers "$HEADERS" --cache-dir "$CACHE"
done < "$OUT/samples.txt"

echo "==================== merge ===================="
"$UV" run --no-project --with biopython python "$SD/merge_cohort_fasta.py" \
	--in-dir "$OUT/fasta" \
	--out "$OUT/cohort_mutated_peptide_sequences.fasta"

echo "[$(date)] stage 2 done"
