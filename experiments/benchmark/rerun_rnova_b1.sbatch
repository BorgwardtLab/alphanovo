#!/bin/bash
#SBATCH --job-name=rnova_b1
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovab1_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovab1_%A_%a.err
#
# Rerun RNoVA at the canonical batch_size=1 for species whose only result is batch=128.
# Batching alters ~22% of decode calls and degrades mod-aware peptide metrics, so the two
# are not comparable; predictions/ holds batch=1 only, predictions_b128/ keeps the archive.
#
# Partition/walltime are passed at submit time, because the two tiers differ:
#   short tier -> co-tenant p.hpcl8/p.hpcl93, --time<=10:30 with --begin=22:00, so capacity
#                 is freed again by 09:00 as the CoC requires for those partitions.
#   long  tier -> H100 p.hpcl91/p.hpcl94g, --time=48:00:00, which has no morning deadline.
#                 The CoC caps >8h jobs at 4 GPUs, so submit that tier with --array=...%4
#                 unless a Slack exemption (>4 GPUs, requested >=24h ahead) is in hand.
#
# Usage: sbatch --partition=... --time=... --array=0-N%K rerun_rnova_b1.sbatch <manifest>
# Manifest: one "<cell>|<species>" per line.
set -uo pipefail
export PATH=/fs/home/hartout/.pixi/bin:$PATH
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST="${1:?usage: sbatch ... rerun_rnova_b1.sbatch <manifest>}"
cd "$REPO" || exit 1

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
cell="${line%%|*}"; sp="${line##*|}"
[ -n "$cell" ] && [ -n "$sp" ] || { echo "FATAL: bad manifest line $SLURM_ARRAY_TASK_ID: '$line'"; exit 1; }

mgf_dir=$(python3 -c "
import yaml,sys
c=yaml.safe_load(open('experiments/benchmark/config/datasets.yaml'))
print(c['root']+'/'+c['cells']['$cell']['mgf_dir'])")
MGF="$mgf_dir/$sp.mgf"
OUT_DIR="$BENCH/predictions/RNoVA/$cell"
OUT="$OUT_DIR/$sp.csv"
mkdir -p "$OUT_DIR"

WANT=$(grep -c '^BEGIN IONS' "$MGF")
echo "=== RNoVA batch=1 | $cell / $sp | $(hostname) | spectra=$WANT ==="

# Resume-safe, and safe against a half-written file: RNoVA emits exactly one row per spectrum
# plus a header, so only a row-count match proves the species finished. A truncated CSV from an
# interrupted run is non-empty, so an existence check would silently accept it as done.
if [ -f "$OUT" ]; then
  GOT=$(( $(wc -l < "$OUT") - 1 ))
  if [ "$GOT" -eq "$WANT" ]; then echo "skip: complete ($GOT/$WANT rows)"; exit 0; fi
  echo "redo: incomplete ($GOT/$WANT rows) -- discarding partial"
  rm -f "$OUT"
fi
rm -f "$(dirname "$OUT")/.$(basename "$OUT").partial."* 2>/dev/null || true

# Must go through pixi: RNoVA's BiasedFlashAttention needs the env's torch 2.7.1
# (`torch.amp.custom_fwd(device_type=...)`); a bare `bash run_isolated.sh` picks up the
# ambient python and dies at import with `torch.amp has no attribute 'custom_fwd'`.
# run_isolated.sh itself refuses to run unless the SeqFiller config is batch_size: 1.
pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e rnova bash -lc \
  "bash \"\$PIXI_PROJECT_ROOT/run_isolated.sh\" $(printf %q "$MGF") $(printf %q "$OUT")"
rc=$?
if [ "$rc" -eq 0 ] && [ -s "$OUT" ]; then
  echo "ok $cell/$sp rows=$(( $(wc -l < "$OUT") - 1 ))"
else
  echo "FAIL $cell/$sp rc=$rc"
fi
exit $rc
