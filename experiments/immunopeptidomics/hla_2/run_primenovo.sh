#!/bin/bash
# Submit the PXD006939-II π-PrimeNovo chain (infer -> adapt+eval+binder), reusing existing MGFs.
# Usage: run_primenovo.sh [dep_jobid]
set -euo pipefail

DATASET=pxd6939; DEP="${1:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

GT=$B/pxd6939_bench/pxd6939_gt.parquet
NT=4

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf; LOG=$WORK/logs
export REPO MGF_DIR WORK GT
DEPFLAG=""; [ -n "$DEP" ] && DEPFLAG="--dependency=afterok:$DEP"

# H100 (p.hpcl91): torch 2.0.1+cu118 has sm_90 SASS (L40S sm_89 would need PTX JIT)
inf=$(sbatch --parsable -p p.hpcl91 --array=0-$((NT-1))%2 -o "$LOG/pn_%A_%a.out" \
      $DEPFLAG --export=ALL "$D/infer_primenovo.sbatch")
echo "primenovo infer: $inf"
fin=$(sbatch --parsable -p p.hpcl94c -o "$LOG/pnfin_%A.out" \
      --dependency=afterok:"$inf" --export=ALL "$D/finalize_primenovo.sbatch")
echo "$DATASET primenovo chain: infer=$inf finalize=$fin"
