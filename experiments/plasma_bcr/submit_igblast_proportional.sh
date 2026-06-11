#!/bin/bash
# Submit one full-depth IgBLAST job per sample with cores proportional to library
# size, so every sample finishes at roughly the same wall-clock time (no straggler
# tail). Records a jobid -> (sample, cores) map for the utilization monitor.
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
EXP="$REPO/experiments/plasma_bcr"
FASTQ_DIR=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR/P1045_BCR_TCR/conc.fastq
LOG_DIR=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results/04_igblast
MAP="$LOG_DIR/job_cores.tsv"

TARGET_CORES=${TARGET_CORES:-360}   # total physical cores to spread across all samples (<=384 on 2 nodes)
MIN_CORES=${MIN_CORES:-8}
MAX_CORES=${MAX_CORES:-48}

mkdir -p "$LOG_DIR"
: > "$MAP"
printf 'jobid\tsample\tcores\tsize_mb\n' >> "$MAP"

# sample -> R1 size (bytes); total for the proportional split.
declare -A SIZE
total=0
for s in $(seq 1 18); do
  r1=$(ls "$FASTQ_DIR"/P1045_BCR_TCR_$(printf '%02d' "$s")_S${s}_*R1_001.fastq.gz)
  bytes=$(stat -c%s "$r1")
  SIZE[$s]=$bytes
  total=$((total + bytes))
done

echo "Total R1 bytes=$total ; target cores=$TARGET_CORES (min=$MIN_CORES max=$MAX_CORES)"
for s in $(seq 1 18); do
  bytes=${SIZE[$s]}
  cores=$(python3 -c "import sys;b,t,tc,mn,mx=map(float,sys.argv[1:]);print(min(int(mx),max(int(mn),round(b/t*tc))))" \
            "$bytes" "$total" "$TARGET_CORES" "$MIN_CORES" "$MAX_CORES")
  nn=$(printf '%02d' "$s")
  jid=$(sbatch --parsable \
        --job-name="pbcr_S${nn}" \
        --cpus-per-task="$cores" \
        --output="$LOG_DIR/slurm_S${nn}_%j.out" \
        --error="$LOG_DIR/slurm_S${nn}_%j.err" \
        --export=ALL,SAMPLE=$s \
        "$EXP/run_igblast_sample.sbatch")
  printf '%s\t%d\t%d\t%.0f\n' "$jid" "$s" "$cores" "$(echo "$bytes/1000000" | bc)" >> "$MAP"
  echo "submitted S${nn}: job $jid with $cores cores ($(($bytes/1000000)) MB)"
done

echo "Job->cores map: $MAP"
awk -F'\t' 'NR>1{sum+=$3} END{print "Total cores requested across all samples:", sum}' "$MAP"
