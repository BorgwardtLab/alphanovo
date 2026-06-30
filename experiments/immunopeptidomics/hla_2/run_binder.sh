#!/bin/bash
# Submit per-model binder validation for one dataset, after its finalize job populates predictions.
# Usage: run_binder.sh {captan|pxd6939|abelin} [finalize_jobid]
set -euo pipefail

DATASET="$1"; DEP="${2:-}"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

case "$DATASET" in
  captan)  GT=$B/monoallelic_bench/captan_gt.parquet;  ALPHANOVO_PRED=$B/monoallelic_bench/predictions/captan; KIND=mono ;;
  pxd6939) GT=$B/pxd6939_bench/pxd6939_gt.parquet;     ALPHANOVO_PRED=$B/pxd6939_bench/predictions;          KIND=multi ;;
  abelin)  GT=$B/abelin_bench/abelin_gt.parquet;       ALPHANOVO_PRED=$B/abelin_bench/predictions;            KIND=mono ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

WORK=$EXT/$DATASET; LOG=$WORK/logs
export REPO GT ALPHANOVO_PRED KIND WORK
DEPFLAG=""; [ -n "$DEP" ] && DEPFLAG="--dependency=afterok:$DEP"
jid=$(sbatch --parsable -p p.hpcl94c -o "$LOG/binder_%A.out" $DEPFLAG --export=ALL "$D/binder.sbatch")
echo "$DATASET binder: $jid (kind=$KIND dep=${DEP:-none})"
