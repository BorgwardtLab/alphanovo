#!/bin/bash
#SBATCH --job-name=proteogen
#SBATCH --partition=p.hpcl94c
#SBATCH --array=1-18%4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/proteogen_%A_%a.out

set -euo pipefail
i=${SLURM_ARRAY_TASK_ID}
GENO=/fs/pool/pool-hartout/alphanovo/tools/genome
WGS=/fs/pool/pool-mann-projects/MaxZ/WGS/WGS_cohort
PRED_DIR=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR/alphanovo
s=$(printf "s%02d" "$i")
PRED=$(ls "$PRED_DIR"/*_Ind${i}_*_predictions.csv)
OUT=${OUT_ROOT:-results_proteogenomics}/Ind${i}

# s04 has no usable Mutect2/Manta VCF -> run Ind4 ref-only with header-only stand-ins
# (do NOT drop it; its plasma peptides still map against the reference).
EMPTY=$(mktemp --suffix=.vcf)
printf '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n' > "$EMPTY"
MUT="$WGS/$s/results/Mutect2/$s.Tumor.Mutect2.vcf"; [ -f "$MUT" ] || MUT="$EMPTY"
MAN="$WGS/$s/results/Manta/$s.Tumor.Manta.vcf";   [ -f "$MAN" ] || MAN="$EMPTY"

uv run python -m alphanovo.proteogenomics.cli run-donor \
  --predictions "$PRED" \
  --ref-fasta "$GENO/homo_sapiens.110.fasta" \
  --gtf "$GENO/homo_sapiens.110.gtf" \
  --mutect2-vcf "$MUT" \
  --manta-vcf "$MAN" \
  --out-dir "$OUT" \
  --q-cutoff 0.01
rm -f "$EMPTY"
