#!/bin/bash
#SBATCH --job-name=proteogen
#SBATCH --partition=p.hpcl94c
#SBATCH --array=1-18%4
#SBATCH --cpus-per-task=32
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --output=logs/proteogen_%A_%a.out

# The pipeline parallelizes within and across chromosomes over a copy-on-write fork pool;
# it auto-detects $SLURM_CPUS_PER_TASK workers. Override --partition / --cpus-per-task to
# scale to whatever hardware is free (the reference is shared read-only, so memory is roughly
# constant in the worker count: ~ref + GTF + a small per-worker window working set).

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
  --q-cutoff 0.01 \
  --min-seed "${MIN_SEED:-6}"
rm -f "$EMPTY"
