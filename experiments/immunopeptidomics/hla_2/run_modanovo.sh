#!/bin/bash
# Submit the PXD006939-II ModaNovo chain (infer -> adapt+eval+binder), reusing existing MGFs.
# Usage: run_modanovo.sh [dep_jobid]
set -euo pipefail

DATASET=pxd6939; DEP="${1:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

GT=$B/pxd6939_bench/pxd6939_gt.parquet
NT=4; PART=p.hpcl93

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf; LOG=$WORK/logs
export REPO MGF_DIR WORK GT
DEPFLAG=""; [ -n "$DEP" ] && DEPFLAG="--dependency=afterok:$DEP"

inf=$(sbatch --parsable -p "$PART" --array=0-$((NT-1))%3 -o "$LOG/mod_%A_%a.out" \
      $DEPFLAG --export=ALL "$D/infer_modanovo.sbatch")
echo "modanovo infer: $inf"
fin=$(sbatch --parsable -p p.hpcl94c -o "$LOG/modfin_%A.out" \
      --dependency=afterok:"$inf" --export=ALL "$D/finalize_modanovo.sbatch")
echo "$DATASET modanovo chain: infer=$inf finalize=$fin"
