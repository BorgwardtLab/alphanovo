#!/bin/bash
#SBATCH --job-name=bench_piprime
#SBATCH --partition=p.hpcl93,p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/piprime_%x_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/piprime_%x_%j.err
set -uo pipefail
VENV=/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310
SRC_REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/pi-PrimeNovo
CKPT=/fs/pool/pool-mann-borgwardt/alphanovo/models/piprimenovo/model_massive.ckpt
BEAMS=${BEAMS:-40}
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# The upstream clone ships `n_beams: 5 # No beam search`; envs/ctc/setup.sh rewrites the
# in-repo clone to the paper-recommended 40, but this driver runs SRC_REPO, which it never
# touched -- so every earlier run decoded at beam=5. Stage a private copy per job and set
# the width there: SRC_REPO stays pristine and concurrent jobs cannot race on its config.
REPO=$(mktemp -d)/pi-PrimeNovo
cp -a "$SRC_REPO" "$REPO"
trap 'rm -rf "$(dirname "$REPO")"' EXIT
sed -i -E "s/^n_beams: .*/n_beams: ${BEAMS}  # benchmark: paper-recommended CTC beam width/" "$REPO/PrimeNovo/config.yaml"
grep -q "^n_beams: ${BEAMS}\b" "$REPO/PrimeNovo/config.yaml" || { echo "FATAL: n_beams not set to ${BEAMS}"; exit 1; }
echo "PrimeNovo config: $(grep '^n_beams:' "$REPO/PrimeNovo/config.yaml")"

mkdir -p "$OUT"
echo "PiPrimeNovo on $MGFDIR -> $OUT (beams=$BEAMS)"
for mgf in "$MGFDIR"/*.mgf; do
  sp=$(basename "$mgf" .mgf)
  # Resume-safe: PiPrimeNovo has no internal resume, so a walltime kill would otherwise redo
  # every completed species on requeue. Skip only on a VERIFIED-complete file: PiPrimeNovo
  # emits exactly one row per spectrum plus a header, so compare against the source MGF
  # rather than trusting mere existence (a half-written file is non-empty too).
  if [ -f "$OUT/$sp.tsv" ]; then
    want=$(grep -c '^BEGIN IONS' "$mgf")
    got=$(( $(wc -l < "$OUT/$sp.tsv") - 1 ))
    if [ "$got" -eq "$want" ]; then echo "skip $sp (complete: $got/$want)"; continue; fi
    echo "redo $sp (incomplete: $got/$want)"; rm -f "$OUT/$sp.tsv"
  fi
  work=$(mktemp -d)
  ( cd "$work" && PYTHONPATH="$REPO" python -m PrimeNovo.PrimeNovo --mode=denovo --peak_path="$mgf" --model="$CKPT" ) || echo "FAIL $sp"
  if [ -f "$work/denovo.tsv" ]; then
    # $work is node-local, $OUT is GPFS: `mv` across filesystems is copy-then-unlink, not
    # atomic, so an interrupt can leave a truncated .tsv. Stage inside $OUT, then rename.
    part="$OUT/.$sp.tsv.partial.$$"
    cp "$work/denovo.tsv" "$part" && mv -f "$part" "$OUT/$sp.tsv" && echo "ok $sp" || { echo "publish failed $sp"; rm -f "$part"; }
  else
    echo "no denovo.tsv for $sp"
  fi
  rm -rf "$work"
done
echo "=== done; outputs ==="; ls -la "$OUT"
