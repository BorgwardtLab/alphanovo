#!/bin/bash
# Submit the external-model benchmark chain (convert -> infer Casanovo+InstaNovo(+) -> adapt+eval)
# for PXD006939-II. Usage: run_external.sh
set -euo pipefail

DATASET=pxd6939
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
CAMPAIGN=experiments.immunopeptidomics.shared.campaign
CAS_CKPT=/fs/pool/pool-hartout/.cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt

HDF_DIR=$B/pxd6939_bench/hdf
GT=$B/pxd6939_bench/pxd6939_gt.parquet
ALPHANOVO_PRED=$(uv run python -m "$CAMPAIGN" hla2_pxd6939 alphanovo)
NT=4; PART=p.hpcl91
ALPHABET_CONTRACT=$(uv run --no-sync python -m "$CAMPAIGN" "hla2_$DATASET" --alphabet-contract alphanovo)

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf; LOG=$WORK/logs
mkdir -p "$MGF_DIR" "$LOG"
export REPO HDF_DIR GT MGF_DIR WORK CAS_CKPT ALPHANOVO_PRED ALPHABET_CONTRACT

cv=$(sbatch --parsable -p p.hpcl94c --array=0-19%10 -o "$LOG/conv_%A_%a.out" \
     --export=ALL "$D/convert.sbatch")
echo "convert: $cv"

inf=$(sbatch --parsable -p "$PART" --array=0-$((NT-1))%3 -o "$LOG/infer_%A_%a.out" \
      --dependency=afterok:"$cv" --export=ALL "$D/infer.sbatch")
echo "infer:   $inf  (NT=$NT on $PART)"

fin=$(sbatch --parsable -p p.hpcl94c -o "$LOG/finalize_%A.out" \
      --dependency=afterok:"$inf" --export=ALL "$D/finalize.sbatch")
echo "finalize: $fin"
echo "$DATASET chain: convert=$cv infer=$inf finalize=$fin"
