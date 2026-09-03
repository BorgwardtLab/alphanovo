#!/bin/bash
# Submit the external-model benchmark chain (convert -> infer Casanovo+InstaNovo(+) -> adapt+eval)
# for one dataset. Usage: run_external.sh {captan|pxd6939|abelin}
set -euo pipefail

DATASET="$1"
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
EXT=$B/external_bench
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
CAMPAIGN=experiments.immunopeptidomics.shared.campaign
CAS_CKPT=/fs/pool/pool-hartout/.cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt

case "$DATASET" in
  captan)  HDF_DIR=$B/monoallelic_bench/hdf/captan; GT=$B/monoallelic_bench/captan_gt.parquet;
           ALPHANOVO_PRED=$B/monoallelic_bench/predictions/captan; NT=14; PART=p.hpcl91 ;;
  pxd6939) HDF_DIR=$B/pxd6939_bench/hdf; GT=$B/pxd6939_bench/pxd6939_gt.parquet;
           ALPHANOVO_PRED=$(uv run python -m "$CAMPAIGN" hla2_pxd6939 alphanovo); NT=4; PART=p.hpcl91 ;;
  abelin)  HDF_DIR=$B/abelin_bench/hdf; GT=$B/abelin_bench/abelin_gt.parquet;
           ALPHANOVO_PRED=$B/abelin_bench/predictions; NT=16; PART=p.hpcl93 ;;
  *) echo "unknown dataset $DATASET"; exit 1 ;;
esac

WORK=$EXT/$DATASET; MGF_DIR=$WORK/mgf; LOG=$WORK/logs
mkdir -p "$MGF_DIR" "$LOG"
export REPO HDF_DIR GT MGF_DIR WORK CAS_CKPT ALPHANOVO_PRED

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
