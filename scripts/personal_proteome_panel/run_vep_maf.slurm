#!/bin/bash
##############################################################################
## Stage 1: VEP annotation -> vcf2maf MAF for the P1044 WGS cohort.
##
## Reproduces MoCaSeq's repository/SNV_RunVEP.sh (Mutect2 / tumour-only) using
## the local VEP 96.3 cache (fully offline -> safe on compute nodes), with the
## fixed vcf2maf (vcf2maf_fixed.pl) that uses the running perl interpreter
## instead of the stale $Config{perlpath} baked into the conda perl.
##
## Reads ONLY from pool-mann-projects; writes ONLY to pool-hartout.
##############################################################################
#SBATCH --job-name=ppp_vep_maf
#SBATCH --partition=p.hpcl94c
#SBATCH --array=1-18
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/pool/pool-hartout/alphanovo/wgs/logs/vep_maf_%A_%a.out
#SBATCH --error=/fs/pool/pool-hartout/alphanovo/wgs/logs/vep_maf_%A_%a.err

set -euo pipefail

PROJ=/fs/pool/pool-mann-projects
OUT=/fs/pool/pool-hartout/alphanovo/wgs
SD=/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel/scripts/personal_proteome_panel
CONDA_ENV=$PROJ/MaxZ/conda_envs/genomeseq
GENOME=$PROJ/MaxZ/MoCaSeq/ref/GRCh38.p14/GRCh38.p14.fna
VEP_DATA=$PROJ/MaxZ/MoCaSeq/ref/GRCh38.p14/VEP
VEP_PATH=$CONDA_ENV/share/ensembl-vep-96.3-0

sample=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$OUT/samples.txt")
in_vcf=$PROJ/MaxZ/WGS/WGS_cohort/$sample/results/Mutect2/$sample.Tumor.Mutect2.vcf
out_maf=$OUT/maf/$sample.Tumor.Mutect2.vep.maf
export TMPDIR=$OUT/tmp/$sample
mkdir -p "$TMPDIR"

echo "[$(date)] sample=$sample task=${SLURM_ARRAY_TASK_ID} host=$(hostname)"
echo "  in : $in_vcf"
echo "  out: $out_maf"
[ -s "$in_vcf" ] || { echo "ERROR: missing/empty input VCF"; exit 1; }

set +u  # conda activation scripts are not 'set -u'-safe (ADDR2LINE unbound)
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
set -u

perl "$SD/vcf2maf_fixed.pl" \
	--input-vcf "$in_vcf" \
	--output-maf "$out_maf" \
	--vep-path "$VEP_PATH" \
	--vep-data "$VEP_DATA" \
	--vep-overwrite \
	--ncbi-build GRCh38 \
	--ref-fasta "$GENOME" \
	--vcf-tumor-id Tumor \
	--tumor-id "$sample" \
	--species homo_sapiens \
	--cache-version 96 \
	--vep-forks "${SLURM_CPUS_PER_TASK}"

# vcf2maf leaves an intermediate VEP VCF next to the MAF; drop it to save space.
rm -f "$OUT/maf/$sample.Tumor.Mutect2.vep.vcf" "$OUT/maf/$sample.Tumor.Mutect2.vep.vcf_warnings.txt"
rm -rf "$TMPDIR"
echo "[$(date)] done sample=$sample -> $(grep -vc '^#' "$out_maf") MAF rows"
