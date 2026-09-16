#!/bin/bash
#SBATCH --job-name=piprime40_sp
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ppsp_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/ppsp_%A_%a.err
#
# One PiPrimeNovo species per job, so work can be placed by size:
#   BIG   species -> full H100 (--gres=gpu:1)
#   SMALL species -> 1g.10gb MIG slice (--gres=gpu:h100_pcie_1g.10gb:1). A 1g slice is ~1/7 of a
#                    card so it crawls, but PiPrimeNovo runs ~83 spectra/s and small species are
#                    <=150k spectra, so even a 3x penalty stays ~1.4h. Never put a big species on
#                    a 1g slice -- Bacillus would go from 4.5h to ~13.5h for no reason.
# The per-cell driver (run_piprimenovo_cell.sbatch) loops a whole cell serially on one card and
# cannot be placed this way; this one exists to use the otherwise-idle MIG slices.
#
# Usage: sbatch --gres=... --array=0-N%K run_piprimenovo_species.sbatch <manifest>
# Manifest: one "<cell>|<species>" per line.
set -uo pipefail
export PATH=/fs/home/hartout/.pixi/bin:$PATH
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
BENCH="${BENCH:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628}"
VENV="${VENV:-/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310}"
SRC_REPO="${SRC_REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/pi-PrimeNovo}"
CKPT="${CKPT:-/fs/pool/pool-mann-borgwardt/alphanovo/models/piprimenovo/model_massive.ckpt}"
BEAMS=${BEAMS:-40}
MANIFEST="${1:?usage: sbatch ... run_piprimenovo_species.sbatch <manifest>}"
cd "$REPO" || exit 1

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
cell="${line%%|*}"; sp="${line##*|}"
[ -n "$cell" ] && [ -n "$sp" ] || { echo "FATAL: bad manifest line $SLURM_ARRAY_TASK_ID: '$line'"; exit 1; }

mgf_dir="${MGF_DIR:-$(python3 -c "
import yaml; d=yaml.safe_load(open('experiments/benchmark/config/datasets.yaml'))
print(d['root']+'/'+d['cells']['$cell']['mgf_dir'])")}"
MGF="$mgf_dir/$sp.mgf"
OUT_DIR="$BENCH/predictions/PiPrimeNovo/$cell"; mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/$sp.tsv"
[ -f "$MGF" ] || { echo "FATAL: missing MGF $MGF"; exit 1; }
WANT=$(grep -c '^BEGIN IONS' "$MGF") || { echo "FATAL: cannot count spectra in $MGF"; exit 1; }
[ "$WANT" -gt 0 ] || { echo "FATAL: no spectra in $MGF"; exit 1; }
echo "=== PiPrimeNovo beam=$BEAMS | $cell / $sp | $(hostname) | dev=${CUDA_VISIBLE_DEVICES:-?} | spectra=$WANT ==="

prediction_rows() {
  local file=$1 header lines
  [ -f "$file" ] || return 1
  IFS= read -r header < "$file" || return 1
  header="${header%$'\r'}"
  [ "$header" = $'label\tprediction\tcharge\tscore' ] || return 1
  awk -F $'\t' 'NR > 1 && NF != 4 { exit 1 }' "$file" || return 1
  lines=$(wc -l < "$file") || return 1
  [ "$lines" -ge 1 ] || return 1
  printf '%s\n' "$((lines - 1))"
}

# Skip only a VERIFIED-complete file: the exact schema and one row per spectrum.
# A truncated .tsv from an interrupted run is non-empty, so existence alone is insufficient.
if [ -f "$OUT" ]; then
  if GOT=$(prediction_rows "$OUT") && [ "$GOT" -eq "$WANT" ]; then
    echo "skip: complete ($GOT/$WANT rows)"
    exit 0
  fi
  echo "redo: existing output is invalid or incomplete"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
# Upstream ships `n_beams: 5 # No beam search`; stage a private copy so SRC_REPO stays pristine
# and concurrent jobs cannot race on its config.
task_dir=$(mktemp -d) || exit 1
trap 'rm -rf -- "$task_dir"' EXIT
REPO_COPY="$task_dir/pi-PrimeNovo"
cp -a "$SRC_REPO" "$REPO_COPY" || exit 1
sed -i -E "s/^n_beams: .*/n_beams: ${BEAMS}  # benchmark: paper-recommended CTC beam width/" "$REPO_COPY/PrimeNovo/config.yaml"
grep -q "^n_beams: ${BEAMS}\b" "$REPO_COPY/PrimeNovo/config.yaml" || { echo "FATAL: n_beams != $BEAMS"; exit 1; }
echo "config: $(grep '^n_beams:' "$REPO_COPY/PrimeNovo/config.yaml")"

# PrimeNovo has no --output: it always writes ./denovo.tsv into the cwd, so each species needs its
# own working directory or concurrent jobs would clobber one another.
work="$task_dir/work"
mkdir "$work" || exit 1
rc=0
( cd "$work" && PYTHONPATH="$REPO_COPY" python -m PrimeNovo.PrimeNovo --mode=denovo --peak_path="$MGF" --model="$CKPT" ) || rc=$?
candidate="$work/denovo.tsv"
if [ "$rc" -ne 0 ]; then
  echo "FAIL $cell/$sp rc=$rc"
elif ! GOT=$(prediction_rows "$candidate"); then
  echo "FAIL $cell/$sp rc=0 (denovo.tsv is absent or malformed)"
  rc=1
elif [ "$GOT" -ne "$WANT" ]; then
  echo "FAIL $cell/$sp rc=0 (denovo.tsv rows=$GOT/$WANT)"
  rc=1
else
  # $work is node-local, $OUT is GPFS: copy beside the destination, revalidate the
  # staged bytes, then rename so an interrupt cannot expose a partial result.
  part=
  if ! part=$(mktemp "$OUT_DIR/.$sp.tsv.partial.XXXXXX"); then
    echo "FAIL publish staging $cell/$sp"
    rc=1
  elif ! cp "$candidate" "$part"; then
    echo "FAIL publish copy $cell/$sp"
    rc=1
  elif ! STAGED_GOT=$(prediction_rows "$part") || [ "$STAGED_GOT" -ne "$WANT" ]; then
    echo "FAIL publish validation $cell/$sp"
    rc=1
  elif mv -f "$part" "$OUT"; then
    echo "ok $cell/$sp rows=$STAGED_GOT/$WANT"
  else
    echo "FAIL publish rename $cell/$sp"
    rc=1
  fi
  [ -z "$part" ] || rm -f "$part"
fi
exit $rc
