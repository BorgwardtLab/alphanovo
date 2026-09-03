#!/bin/bash
# Submit per-model HLA-II binder validation for one dataset, after its finalize job populates predictions.
# Usage: run_binder.sh {captan|pxd6939|abelin} [finalize_jobid]
#
# The array is sized from the models that actually have predictions on disk (shared/campaign.py), not
# from a list kept here: the binder tables fell five models behind the eval tables for the whole of the
# baseline campaign because every driver in this tree enumerated its own models.
set -euo pipefail

DATASET_ARG="$1"; DEP="${2:-}"
REPO=${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
D=experiments/immunopeptidomics/hla_2
CAMPAIGN=experiments.immunopeptidomics.shared.campaign

# Only the allelic layout is a property of the dataset rather than the registry: PXD006939-II samples
# carry 1-2 DRB1 alleles and are scored best-rank-over-genotype; captan/abelin are monoallelic.
case "$DATASET_ARG" in
  captan)  DATASET=hla2_captan;  KIND=mono ;;
  pxd6939) DATASET=hla2_pxd6939; KIND=multi ;;
  abelin)  DATASET=hla2_abelin;  KIND=mono ;;
  *) echo "unknown dataset $DATASET_ARG"; exit 1 ;;
esac

cd "$REPO"
LOG=$B/external_bench/$DATASET_ARG/logs
mkdir -p "$LOG"
N=$(uv run python -m "$CAMPAIGN" "$DATASET" | wc -l)
export REPO DATASET KIND
DEPFLAG=""; [ -n "$DEP" ] && DEPFLAG="--dependency=afterok:$DEP"
jid=$(sbatch --parsable -p p.hpcl94c --array="1-$N%6" -o "$LOG/binder_%A_%a.out" $DEPFLAG --export=ALL "$D/binder.sbatch")
echo "$DATASET_ARG binder: $jid ($N models, kind=$KIND, dep=${DEP:-none})"
