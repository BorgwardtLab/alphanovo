#!/bin/bash
# Run Casanovo + InstaNovo(+) + Modanovo de novo inference on the A375 10ms/3ms MGFs (L40S, p.hpcl93),
# then convert to per-sample AlphaNovo-schema predictions under data/{casanovo,modanovo,instanovoplus}/<grad>/.
# Reuses the class-II hla_2 inference sbatch scripts unchanged (they are env-driven); only the driver and
# the finalize step are A375-specific. Usage: bash run_external_a375.sh
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
DATA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data
CAS_CKPT=/fs/pool/pool-hartout/.cache/casanovo/casanovo_orbitrap_v5-2-0.ckpt
D=experiments/immunopeptidomics/hla_2
H1=experiments/immunopeptidomics/hla_1
PART=p.hpcl93   # L40S
cd "$REPO"

for GRAD in 10ms 3ms; do
  MGF_DIR=$DATA/mgf/$GRAD
  WORK=$DATA/_ext_a375/$GRAD
  LOG=$WORK/logs
  mkdir -p "$LOG"
  export REPO MGF_DIR WORK DATA GRAD CAS_CKPT

  ci=$(sbatch --parsable -p "$PART" --array=0-1%2 -o "$LOG/ci_%A_%a.out" --export=ALL "$D/infer.sbatch")
  mi=$(sbatch --parsable -p "$PART" --array=0-1%2 -o "$LOG/mi_%A_%a.out" --export=ALL "$D/infer_modanovo.sbatch")
  fin=$(sbatch --parsable -p p.hpcl94c -o "$LOG/fin_%A.out" \
        --dependency=afterok:"$ci":"$mi" --export=ALL "$H1/finalize_external_a375.sbatch")
  echo "$GRAD: casanovo/instanovo=$ci  modanovo=$mi  finalize=$fin"
done
