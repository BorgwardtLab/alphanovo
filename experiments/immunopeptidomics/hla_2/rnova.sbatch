#!/bin/bash
# PXD006939-II RNovA pipeline, multi-GPU file-sharded.
# WORK is the external benchmark directory; GT is the PXD006939-II reference parquet.
#SBATCH -J xrnova
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=192G
#SBATCH -t 24:00:00
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
B=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
IN=$WORK/mgf_rnova
NGPU=${SLURM_GPUS_ON_NODE:-4}
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH

echo "=== RNovA $(basename "$WORK") ($(ls "$IN"/*.mgf | wc -l) mgf, $NGPU GPUs) $(date) ==="
bash "$REPO/$D/rnova_sharded.sh" "$IN" false 5 "$NGPU"

echo "=== adapt RNovA -> predictions ==="
cd "$REPO"
mkdir -p "$WORK/predictions/rnova"
shopt -s nullglob
for f in "$IN"/*_rnova_denovo_seq.csv; do
  uv run python "$SHARED/external_to_predictions.py" rnova "$f" "$WORK/predictions/rnova"
done

echo "=== eval + binder ==="
export NETMHCIIPAN_HOME=$B/netMHCIIpan-4.3
uv run --no-sync python -m experiments.immunopeptidomics.shared.eval_model "$WORK/predictions/rnova" "$GT" "$WORK/eval_rnova" --cohort-path "${COHORT_PATH:-$WORK/input_cohort.json}"
echo "RNOVA $(basename "$WORK") DONE $(date)"
