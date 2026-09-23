#!/bin/bash
# Queue PXD006939-II RNovA: generate complete-input MGFs (CPU) -> 4-GPU sharded run.
# Chains after a prior RNovA job (budget) so only one 4-GPU RNovA runs at a time.
# Usage: run_rnova.sh [budget_dep_jobid]
set -euo pipefail

DATASET=pxd6939; BUDGET_DEP="${1:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

HDF_DIR=$B/pxd6939_bench/hdf
GT=$B/pxd6939_bench/pxd6939_gt.parquet

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf_rnova; LOG=$WORK/logs
mkdir -p "$MGF_DIR" "$LOG"
export REPO HDF_DIR GT WORK MGF_DIR

# 1) generate complete-input MGFs (CPU; convert_slice skips already-present files)
cv=$(sbatch --parsable -p p.hpcl94c --array=0-19%10 -o "$LOG/rnconv_%A_%a.out" \
     --export=ALL "$D/convert.sbatch")
echo "rnova convert: $cv"

# 2) 4-GPU sharded RNovA run, after convert + (optional) prior RNovA for GPU budget
DEP="afterok:$cv"; [ -n "$BUDGET_DEP" ] && DEP="$DEP,afterany:$BUDGET_DEP"
rn=$(sbatch --parsable -p p.hpcl93 -o "$LOG/rnova_%A.out" --dependency="$DEP" \
     --export=ALL "$D/rnova.sbatch")
echo "$DATASET RNovA: $rn (dep=$DEP)"
echo "$rn"  # last line = jobid
