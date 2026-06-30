#!/bin/bash
#SBATCH -J xbind
#SBATCH -c 8
#SBATCH --mem 24G
#SBATCH -t 10:00:00
set -euo pipefail
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
SCRIPT=binder_validation.py
[ "$KIND" = multi ] && SCRIPT=pxd6939_binder.py

for model in alphanovo casanovo instanovo instanovoplus; do
  if [ "$model" = alphanovo ]; then PRED="$ALPHANOVO_PRED"; else PRED="$WORK/predictions/$model"; fi
  if ! ls "$PRED"/*_predictions.csv >/dev/null 2>&1; then echo "skip $model (no preds in $PRED)"; continue; fi
  echo "=== binder $model ($SCRIPT) $(date +%T) ==="
  uv run python "$D/$SCRIPT" "$GT" "$PRED" "$WORK/binder_$model.csv" || echo "binder $model FAILED"
done
echo "BINDER DONE $(date +%T)"
