#!/bin/bash
#SBATCH -J xmod
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
set -euo pipefail
cd "$REPO"
MODPY=/fs/pool/pool-hartout/venvs/modanovo/bin/python
WRAP=$REPO/experiments/immunopeptidomics/shared/modanovo_wrapper.py
CFG=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/modanovo_config.yaml
CKPT=/fs/pool/pool-hartout/tools/weights/modanovo/modanovo_model.ckpt
TASK=$SLURM_ARRAY_TASK_ID; NT=$SLURM_ARRAY_TASK_COUNT

mapfile -t MGFS < <(ls "$MGF_DIR"/*.mgf | sort)
GRP="$WORK/_grpmod/$TASK"; mkdir -p "$GRP"; rm -f "$GRP"/*.mgf
for ((k=TASK; k<${#MGFS[@]}; k+=NT)); do ln -s "${MGFS[$k]}" "$GRP"/; done
nf=$(ls "$GRP"/*.mgf 2>/dev/null | wc -l); echo "task $TASK/$NT: $nf files"
[ "$nf" -eq 0 ] && exit 0

mkdir -p "$WORK/modanovo"
if [ ! -s "$WORK/modanovo/grp$TASK.mztab" ]; then
  echo "[modanovo] start $(date +%T)"
  $MODPY "$WRAP" sequence -c "$CFG" -m "$CKPT" -o "$WORK/modanovo/grp$TASK.mztab" "$GRP"/*.mgf
fi
echo "task $TASK done $(date +%T)"
