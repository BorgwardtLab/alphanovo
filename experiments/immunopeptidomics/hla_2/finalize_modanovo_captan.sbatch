#!/bin/bash
#SBATCH -J modcapfin
#SBATCH -p p.hpcl94c
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 08:00:00
# Refresh the CAPTAn modanovo eval inputs after a (pixi) re-run of infer_modanovo.sbatch: adapt the
# mzTabs to predictions, re-eval GT recall, and re-score NetMHCIIpan binder recovery. Writes
# eval_modanovo_per_allele.csv and binder_recovery_modanovo.csv. CAPTAn has had no figure builders since
# 2026-08-06 (see hla_2/README.md); these tables feed the eval matrix and the denominator audit only.
# Env: REPO, WORK (external_bench/captan), GT.
set -euo pipefail
cd "$REPO"
export NETMHCIIPAN_HOME=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3
export NMII_WORKERS=${NMII_WORKERS:-10}
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared

rm -rf "$WORK/predictions/modanovo"; mkdir -p "$WORK/predictions/modanovo"
echo "=== adapt modanovo ==="
for mztab in "$WORK"/modanovo/grp*.mztab; do
  [ -s "$mztab" ] && uv run python "$SHARED/external_to_predictions.py" modanovo "$mztab" "$WORK/predictions/modanovo"
done
echo "=== eval modanovo -> eval_modanovo_per_allele.csv ==="
uv run python "$SHARED/eval_model.py" "$WORK/predictions/modanovo" "$GT" "$WORK/eval_modanovo"
echo "=== binder_recovery modanovo (NetMHCIIpan) -> binder_recovery_modanovo.csv ==="
uv run python "$D/binder_recovery.py" modanovo "$WORK/binder_recovery_modanovo.csv"
echo "MODANOVO CAPTAN FINALIZE DONE $(date +%T)  preds=$(ls "$WORK"/predictions/modanovo/*_predictions.csv 2>/dev/null | wc -l)"
