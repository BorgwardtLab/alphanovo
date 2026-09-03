#!/bin/bash
# Submit the Modanovo chain (infer -> adapt+eval+binder) for one dataset, reusing existing MGFs.
# Runs after the main finalize (so GPUs are free). Usage: run_modanovo.sh {captan|pxd6939|abelin} [dep_jobid]
set -euo pipefail

DATASET="$1"; DEP="${2:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

case "$DATASET" in
  captan)  GT=$B/monoallelic_bench/captan_gt.parquet;  NT=10; PART=p.hpcl93; KIND=mono ;;
  pxd6939) GT=$B/pxd6939_bench/pxd6939_gt.parquet;     NT=4;  PART=p.hpcl93; KIND=multi ;;
  abelin)  GT=$B/abelin_bench/abelin_gt.parquet;       NT=12; PART=p.hpcl93; KIND=mono ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf; LOG=$WORK/logs
export REPO MGF_DIR WORK GT KIND
DEPFLAG=""; [ -n "$DEP" ] && DEPFLAG="--dependency=afterok:$DEP"

inf=$(sbatch --parsable -p "$PART" --array=0-$((NT-1))%3 -o "$LOG/mod_%A_%a.out" \
      $DEPFLAG --export=ALL "$D/infer_modanovo.sbatch")
echo "modanovo infer: $inf"
fin=$(sbatch --parsable -p p.hpcl94c -o "$LOG/modfin_%A.out" \
      --dependency=afterok:"$inf" --export=ALL "$D/finalize_modanovo.sbatch")
echo "$DATASET modanovo chain: infer=$inf finalize=$fin"
