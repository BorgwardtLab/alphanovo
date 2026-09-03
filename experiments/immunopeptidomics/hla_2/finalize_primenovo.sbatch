#!/bin/bash
#SBATCH -J xpnfin
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
set -euo pipefail
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
mkdir -p "$WORK/predictions/primenovo"

echo "=== adapt primenovo ==="
for tsv in "$WORK"/primenovo/*.tsv; do
  [ -s "$tsv" ] || continue
  base=$(basename "$tsv" .tsv)
  uv run python "$SHARED/external_to_predictions.py" primenovo "$tsv" "$WORK/predictions/primenovo" "$base"
done
echo "=== eval primenovo ==="
uv run python "$SHARED/eval_model.py" "$WORK/predictions/primenovo" "$GT" "$WORK/eval_primenovo"
echo "=== binder primenovo ==="
SCRIPT=binder_validation.py; [ "$KIND" = multi ] && SCRIPT=pxd6939_binder.py
uv run python "$D/$SCRIPT" "$GT" "$WORK/predictions/primenovo" "$WORK/binder_primenovo.csv" || echo "binder primenovo FAILED"
echo "PRIMENOVO DONE $(date +%T)"
