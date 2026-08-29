#!/usr/bin/env bash
set -euo pipefail

: "${OUT_ROOT:?Submitit launcher must set OUT_ROOT}"
: "${SAMPLE:?Submitit launcher must set SAMPLE}"
: "${SLURM_CPUS_PER_TASK:?Submitit must provide SLURM_CPUS_PER_TASK}"
: "${SLURM_JOB_ID:?Submitit must provide SLURM_JOB_ID}"

SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/fs/pool/pool-mann-projects/MaxZ}"
GENOME="${GENOME:-$PROJECT_ROOT/MoCaSeq/ref/GRCh38.p14/GRCh38.p14.fna}"
VEP_DATA="${VEP_DATA:-$PROJECT_ROOT/MoCaSeq/ref/GRCh38.p14/VEP}"
VEP_PATH="${VEP_PATH:-$SD/.pixi/envs/default/bin}"
PIXI="${PIXI:-$HOME/.local/bin/pixi}"
STAGING_ROOT="$OUT_ROOT/staging"
PUBLICATION_ROOT="$OUT_ROOT/publications"
in_vcf="$PROJECT_ROOT/WGS/WGS_cohort/$SAMPLE/results/Mutect2/$SAMPLE.Tumor.Mutect2.vcf"
out_maf="$PUBLICATION_ROOT/maf/$SAMPLE.Tumor.Mutect2.vep.maf"
export TMPDIR="$STAGING_ROOT/tmp/$SLURM_JOB_ID/$SAMPLE"

mkdir -p "$PUBLICATION_ROOT/maf" "$TMPDIR"
[ -s "$in_vcf" ] || { echo "missing input VCF: $in_vcf" >&2; exit 1; }

"$PIXI" run --locked --manifest-path "$SD/pixi.toml" \
	perl "$SD/vcf2maf_fixed.pl" \
	--input-vcf "$in_vcf" \
	--output-maf "$out_maf" \
	--vep-path "$VEP_PATH" \
	--vep-data "$VEP_DATA" \
	--vep-overwrite \
	--ncbi-build GRCh38 \
	--ref-fasta "$GENOME" \
	--vcf-tumor-id Tumor \
	--tumor-id "$SAMPLE" \
	--species homo_sapiens \
	--cache-version 96 \
	--vep-forks "$SLURM_CPUS_PER_TASK"

rm -f "$PUBLICATION_ROOT/maf/$SAMPLE.Tumor.Mutect2.vep.vcf" \
	"$PUBLICATION_ROOT/maf/$SAMPLE.Tumor.Mutect2.vep.vcf_warnings.txt"
rm -rf "$TMPDIR"
echo "sample=$SAMPLE maf_rows=$(grep -vc '^#' "$out_maf")"
