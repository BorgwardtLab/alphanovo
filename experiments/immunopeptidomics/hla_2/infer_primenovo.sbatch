#!/bin/bash
#SBATCH -J xpn
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
set -euo pipefail
PNENV=/fs/pool/pool-hartout/venvs/primenovo
REPO=/fs/pool/pool-hartout/tools/pi-PrimeNovo
CKPT=/fs/pool/pool-hartout/tools/weights/model_massive.ckpt
export PYTHONPATH=$REPO  # lets `-m PrimeNovo.PrimeNovo` import from any cwd
TASK=$SLURM_ARRAY_TASK_ID; NT=$SLURM_ARRAY_TASK_COUNT

mapfile -t MGFS < <(ls "$MGF_DIR"/*.mgf | sort)
mkdir -p "$WORK/primenovo"
TMP="$WORK/_pn_tmp/$TASK"; mkdir -p "$TMP"; cd "$TMP"  # denovo.tsv lands here (per-task, no collision)

for ((k=TASK; k<${#MGFS[@]}; k+=NT)); do
  mgf="${MGFS[$k]}"; base=$(basename "$mgf" .mgf)
  out="$WORK/primenovo/${base}.tsv"
  [ -s "$out" ] && { echo "skip $base"; continue; }
  rm -f denovo.tsv
  echo "[primenovo] $base $(date +%T)"
  "$PNENV/bin/python" -m PrimeNovo.PrimeNovo --mode=denovo --peak_path="$mgf" --model="$CKPT" || echo "FAILED $base"
  if [ -f denovo.tsv ]; then mv denovo.tsv "$out"; else echo "no denovo.tsv for $base"; fi
done
echo "task $TASK done $(date +%T)"
