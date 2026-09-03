#!/bin/bash
# Re-inference array over $BENCH/manifests/reinference.tsv (one species per task).
#
# Built by experiments/benchmark/build_reinference_manifest.py. Rows are
# MODEL \t CELL \t SPECIES \t MGF \t OUT \t REASON \t SIZE, largest input first.
#
# Partitions follow the cluster CoC: single-GPU work goes to p.hpcl91 with
# p.hpcl94g as fallback, never the co-tenant p.hpcl8/p.hpcl93 pools. Walltime
# stays under 8h to remain in the CoC's short-job band, where the per-user
# ceiling is 10 GPUs.
#
# Submit with an explicit concurrency cap; the CoC requires one. Use
#   sbatch --array=1-<n>%4  ... no prior arrangement needed
#   sbatch --array=1-<n>%8  ... needs the >4-GPU Slack request filed >=24h ahead
# 10 is the hard per-user ceiling in this band, so %8 still leaves headroom.
# The 2026-07-27 ModaNovo v1.0.0 re-inference ran at %8 under that request.
#
# Placement is per-model and NOT optional. The defaults below suit ModaNovo and
# other H100-compatible models. PiHelixNovo and PiHelixNovo2 MUST use a dedicated
# manifest and override both placement directives:
#   sbatch --partition=p.hpcl93 --gres=gpu:l40s:1 \
#          --export=ALL,REINF_MANIFEST=$BENCH/manifests/reinference_helix.tsv ...
# Both registry entries use the authors' torch 1.13.1+cu117 runtime. Its gencode
# list stops at sm_86 and ships no PTX, so on an sm_90 Hopper card there is
# neither a cubin nor anything to JIT from. PyTorch prints "CUDA capability
# sm_90 is not compatible" and the CUB prefix-scan behind nonzero()/masked
# indexing returns garbage: decoding either feeds pad_sequence an empty list or
# requests ~2^30 rows of `memories` (a 616448 GiB allocation). L40S is sm_89 and
# runs the sm_86 cubins cleanly. p.hpcl93 is co-tenant, so 09:00-22:00 the cap is
# 6 GPUs / 3 nodes there.
#SBATCH --job-name=reinf
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
# Full H100, never a MIG slice. hpcl9101 advertises gpu:h100_pcie_2g.20gb (20 GB
# slices); a bare `gpu:1` matches those, and ModaNovo's predict_batch_size of
# 2048 exhausts 20 GB on the large cells (nine_v1_leaked yeast, 571,655 spectra,
# died rc=248 there). Naming the h100 type restricts placement to the 80 GB cards.
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=07:45:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/reinf_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/reinf_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST="${REINF_MANIFEST:-$BENCH/manifests/reinference.tsv}"

export PATH="/fs/home/hartout/.pixi/bin:$PATH"

cd "$REPO" || exit 1

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [[ -z "$line" ]]; then
  echo "no manifest row at index $SLURM_ARRAY_TASK_ID" >&2
  exit 1
fi
IFS=$'\t' read -r MODEL CELL SPECIES MGF OUT REASON SIZE <<<"$line"
echo "=== task $SLURM_ARRAY_TASK_ID: $MODEL / $CELL / $SPECIES ($REASON, $SIZE bytes) on $(hostname) ==="
echo "    mgf: $MGF"
echo "    out: $OUT"

case "$MODEL" in
  PiHelixNovo|PiHelixNovo2)
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader)"
    if [[ "${SLURM_JOB_PARTITION:-}" != "p.hpcl93" || "$GPU_NAME" != *L40S* ]]; then
      echo "FAILED: $MODEL requires p.hpcl93 with an L40S GPU; got partition=${SLURM_JOB_PARTITION:-unset} gpu=${GPU_NAME:-unset}" >&2
      exit 75
    fi
    ;;
esac

# Never inherit TMPDIR from the login environment: it points at shared GPFS that
# gets pruned mid-run. select_tmpdir.sh prefers node-local NVMe, then node-local
# disk, then a private GPFS directory, and cleans up on exit. Sized off the input
# because pi-HelixNovo caches every spectrum from the MGF, plus 5 GB of slack.
MGF_GB=$(( SIZE / 1000000000 + 5 ))
REQUIRED_GB="$MGF_GB" BENCH_TMP_FALLBACK="$BENCH/tmp" source "$REPO/experiments/benchmark/select_tmpdir.sh" || exit 1
if [[ "$MODEL" == "PiHelixNovo2" ]]; then
  export PIHELIXNOVO2_TMPDIR="$TMPDIR/pihelixnovo2/$SLURM_ARRAY_TASK_ID"
fi

N_SPECTRA=$(grep -c '^BEGIN IONS' "$MGF")
echo "    spectra: $N_SPECTRA"

# Existing output is reusable only for a task that was missing when the
# manifest was built. Wholesale-stale tasks must run even when their old file
# has the expected cardinality: completeness does not make an invalid runtime
# or checkpoint trustworthy.
rows_of() {
  case "$1" in
    *.mztab) grep -c '^PSM' "$1" ;;
    *) echo $(( $(wc -l < "$1") - 1 )) ;;
  esac
}

if [[ "$REASON" == "missing" ]] && [[ -s "$OUT" ]] && [[ "$(rows_of "$OUT")" -eq "$N_SPECTRA" ]]; then
  echo "output created since manifest build ($N_SPECTRA rows); skipping"
  exit 0
fi

mkdir -p "$(dirname "$OUT")"

uv run python - "$MODEL" "$MGF" "$OUT" "$N_SPECTRA" <<'PY'
import subprocess
import sys
from pathlib import Path

from experiments.benchmark.models.competitor_runner import build_run_command
from experiments.benchmark.registry import load_models
from experiments.benchmark.run_helixnovo2 import rerun_and_replace

model_name, mgf, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
expected_rows = int(sys.argv[4])
model = load_models("experiments/benchmark/config/models.yaml")[model_name]
if model_name == "PiHelixNovo2":
    rows = rerun_and_replace(model, mgf, out, expected_rows)
    print(f"published atomic PiHelixNovo2 reinference ({rows} rows)", flush=True)
    sys.exit(0)
cmd = build_run_command(model, mgf, out)
print("RUN:", cmd[-1][:200], flush=True)
sys.exit(subprocess.run(cmd).returncode)
PY
rc=$?

if [[ $rc -ne 0 ]]; then
  echo "FAILED rc=$rc for $MODEL/$CELL/$SPECIES" >&2
  exit $rc
fi
if [[ ! -s "$OUT" ]]; then
  echo "FAILED: command succeeded but wrote no output: $OUT" >&2
  exit 1
fi

# PiHelixNovo and the other dense exporters must emit one row per spectrum.
# ModaNovo legitimately omits spectra rejected by Depthcharge or producing no
# decoded PSM; its successful process may therefore emit fewer rows, and the
# scorer subsequently proves each retained row's identity from opt_title,
# precursor charge and precursor m/z. More rows than source spectra are invalid
# for every model.
ROWS=$(rows_of "$OUT")
if [[ "$ROWS" -gt "$N_SPECTRA" ]] || { [[ "$MODEL" != "ModaNovo" ]] && [[ "$ROWS" -ne "$N_SPECTRA" ]]; }; then
  echo "FAILED: $OUT has $ROWS rows but $MGF has $N_SPECTRA spectra" >&2
  exit 1
fi
echo "OK $MODEL/$CELL/$SPECIES -> $OUT ($ROWS/$N_SPECTRA rows, $(stat -c%s "$OUT") bytes)"
