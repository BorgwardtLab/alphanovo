#!/bin/bash
# Queue an RNovA run for one dataset: generate SCANS labeled-only MGFs (CPU) -> 4-GPU sharded run.
# Chains after a prior RNovA job (budget) so only one 4-GPU RNovA runs at a time.
# Usage: run_rnova.sh {captan|pxd6939|abelin} [budget_dep_jobid]
set -euo pipefail

DATASET="$1"; BUDGET_DEP="${2:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

case "$DATASET" in
  captan)  HDF_DIR=$B/monoallelic_bench/hdf/captan; GT=$B/monoallelic_bench/captan_gt.parquet; KIND=mono ;;
  pxd6939) HDF_DIR=$B/pxd6939_bench/hdf;            GT=$B/pxd6939_bench/pxd6939_gt.parquet;     KIND=multi ;;
  abelin)  HDF_DIR=$B/abelin_bench/hdf;             GT=$B/abelin_bench/abelin_gt.parquet;       KIND=mono ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf_rnova; LOG=$WORK/logs
mkdir -p "$MGF_DIR" "$LOG"
export REPO HDF_DIR GT WORK KIND MGF_DIR

# 1) generate SCANS labeled-only MGFs (CPU; convert_slice skips already-present files)
cv=$(sbatch --parsable -p p.hpcl94c --array=0-19%10 -o "$LOG/rnconv_%A_%a.out" \
     --export=ALL "$D/convert.sbatch")
echo "rnova convert: $cv"

# 2) 4-GPU sharded RNovA run, after convert + (optional) prior RNovA for GPU budget
DEP="afterok:$cv"; [ -n "$BUDGET_DEP" ] && DEP="$DEP,afterany:$BUDGET_DEP"
rn=$(sbatch --parsable -p p.hpcl93 -o "$LOG/rnova_%A.out" --dependency="$DEP" \
     --export=ALL "$D/rnova.sbatch")
echo "$DATASET RNovA: $rn (dep=$DEP)"
echo "$rn"  # last line = jobid, for chaining the next dataset
