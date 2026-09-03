#!/bin/bash
#SBATCH -J xinfer
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
set -euo pipefail
cd "$REPO"
CAS=/fs/pool/pool-hartout/venvs/casanovo/bin/casanovo
INO=/fs/pool/pool-hartout/venvs/instanovo/bin/instanovo
TASK=$SLURM_ARRAY_TASK_ID; NT=$SLURM_ARRAY_TASK_COUNT

mapfile -t MGFS < <(ls "$MGF_DIR"/*.mgf | sort)
GRP="$WORK/_grp/$TASK"; mkdir -p "$GRP"; rm -f "$GRP"/*.mgf
for ((k=TASK; k<${#MGFS[@]}; k+=NT)); do ln -s "${MGFS[$k]}" "$GRP"/; done
nf=$(ls "$GRP"/*.mgf 2>/dev/null | wc -l)
echo "task $TASK/$NT: $nf files"
[ "$nf" -eq 0 ] && exit 0

mkdir -p "$WORK/casanovo" "$WORK/instanovo"
if [ ! -s "$WORK/casanovo/grp$TASK.mztab" ]; then
  echo "[casanovo] start $(date +%T)"
  $CAS sequence -d "$WORK/casanovo" -o "grp$TASK" -f --model "$CAS_CKPT" "$GRP"/*.mgf
fi
if [ ! -s "$WORK/instanovo/grp$TASK.csv" ]; then
  echo "[instanovo] start $(date +%T)"
  $INO predict --data-path "$GRP/*.mgf" --output-path "$WORK/instanovo/grp$TASK.csv" \
       --instanovo-model instanovo-v1.2.0 --denovo
fi
echo "task $TASK done $(date +%T)"
