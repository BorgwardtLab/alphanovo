#!/bin/bash
#SBATCH -J xmodfin
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
set -euo pipefail
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
mkdir -p "$WORK/predictions/modanovo"

echo "=== adapt modanovo ==="
for mztab in "$WORK"/modanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$mztab" "$WORK/predictions/modanovo"
done
echo "=== eval modanovo ==="
uv run python "$SHARED/eval_model.py" "$WORK/predictions/modanovo" "$GT" "$WORK/eval_modanovo"
echo "=== binder modanovo ==="
SCRIPT=binder_validation.py; [ "$KIND" = multi ] && SCRIPT=pxd6939_binder.py
uv run python "$D/$SCRIPT" "$GT" "$WORK/predictions/modanovo" "$WORK/binder_modanovo.csv" || echo "binder modanovo FAILED"
echo "MODANOVO DONE $(date +%T)"
