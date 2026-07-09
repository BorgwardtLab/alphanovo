#!/bin/bash
#SBATCH -J pxdrnfin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/pxd6939/logs/rnovafin_%A.log
# Finalize RNovA for the class-II PXD006939 cross-dataset panel. SeqFiller + FDR are already done
# (39 *_seq001fdr.csv on disk); this is the CPU tail of rnova.sbatch: adapt -> eval -> class-II binder.
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
cd "$REPO"
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
WORK=$B/external_bench/pxd6939
IN=$WORK/mgf_rnova
GT=$B/pxd6939_bench/pxd6939_gt.parquet
mkdir -p "$WORK/predictions/rnova" "$WORK/logs"

echo "=== adapt RNovA seq001fdr -> predictions/rnova $(date) ==="
shopt -s nullglob
for f in "$IN"/*_rnova_denovo_seq001fdr.csv; do
  uv run python "$SHARED/external_to_predictions.py" rnova "$f" "$WORK/predictions/rnova"
done

echo "=== recall eval $(date) ==="
export NETMHCIIPAN_HOME=$B/netMHCIIpan-4.3
uv run python "$SHARED/eval_model.py" "$WORK/predictions/rnova" "$GT" "$WORK/eval_rnova"

echo "=== class-II binder validation $(date) ==="
uv run python "$D/pxd6939_binder.py" "$GT" "$WORK/predictions/rnova" "$WORK/binder_rnova.csv" || echo "binder rnova FAILED"
echo "PXD6939 RNOVA FINALIZE DONE $(date)"
