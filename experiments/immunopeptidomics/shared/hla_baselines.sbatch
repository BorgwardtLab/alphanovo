#!/bin/bash
# Run one (model, run) pair of the PXD006939 HLA baseline campaign.
#
# Rows come from `hla_baselines.py manifest`, one per array task:
#   MODEL_KEY \t REGISTRY_NAME \t BENCH \t RAWBASE \t MGF \t RAW_OUT \t SIZE
#
# The only hard placement rule is a FULL card, never a MIG slice. There is no Hopper requirement
# anywhere: AdaNovo (torch 2.1.2+cu121), ContraNovo and RefineNovo (2.1.0+cu121) all ship
# sm_50..sm_90, so an L40S or an RTX 5000 serves them exactly as well as an H100. Submit twice, and
# give the first group every partition -- pinning it to `gpu:h100:1` only queues it behind the most
# contended pool on the cluster for no benefit.
#
#   hopper      AdaNovo, ContraNovo, RefineNovo -- any full card.
#     sbatch --partition=p.hpcl91,p.hpcl94g,p.hpcl93,p.hpcl8 --gres=gpu:1 --exclude=hpcl9101 \
#            --array=1-<n>%24 --export=ALL,HLA_MANIFEST=<tsv> hla_baselines.sbatch
#     --exclude=hpcl9101 is required with a bare `gpu:1`: hpcl9101 is the only MIG node in any of
#     the four partitions (it advertises h100_pcie_2g.20gb / 1g.10gb slices), a bare `gpu:1` matches
#     those slices, and the guard below then burns the slot on exit 75. Excluding the one node keeps
#     the 12 full H100s on hpcl9102/03/04 that dropping p.hpcl91 wholesale would throw away.
#     RTX 5000 is 16 GB against the L40S's 48 GB; on CUDA OOM drop p.hpcl8 rather than lowering the
#     authors' batch size, because the recommended decoding settings are what keep the comparison fair.
#
#   pre_hopper  pi-HelixNovo, pi-HelixNovo 2 -- anything BUT Hopper.
#     sbatch --partition=p.hpcl8,p.hpcl93 --gres=gpu:1 \
#            --array=1-<n>%32 --export=ALL,HLA_MANIFEST=<tsv> hla_baselines.sbatch
#
# The `--arch` split in hla_baselines.py is therefore about EXCLUDING Hopper for the helix pair, not
# about requiring it for the other three.
#
# Both pin torch 1.13.1+cu117, whose gencode list stops at sm_86 and ships no PTX. On an sm_90 card
# there is neither a cubin nor anything to JIT: PyTorch prints "CUDA capability sm_90 is not
# compatible", and the CUB prefix-scan behind nonzero() then returns garbage, so decoding either
# hands pad_sequence an empty list or asks for ~2^30 rows of `memories`. It does not fail cleanly,
# which is why the guard below refuses to start rather than trusting the partition string.
#
# The concurrency caps above exceed the cluster CoC's 10-GPU short-job ceiling. That was an explicit
# session-level decision taken while the cluster was idle; re-check `sinfo` before reusing them.
#SBATCH --job-name=hlabase
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/logs/hlabase_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/logs/hlabase_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH_TMP=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/tmp
export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd "$REPO" || exit 1

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$HLA_MANIFEST")
if [[ -z "$line" ]]; then
  echo "no manifest row at index $SLURM_ARRAY_TASK_ID" >&2
  exit 1
fi
IFS=$'\t' read -r MODEL REGISTRY BENCH RAWBASE MGF RAW_OUT SIZE <<<"$line"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "=== task $SLURM_ARRAY_TASK_ID: $REGISTRY / $BENCH / $RAWBASE on $(hostname) [$GPU cc=$CAP] ==="

case "$MODEL" in
  helixnovo|helixnovo2)
    if [[ "$CAP" == 9.* ]]; then
      echo "FAILED: $REGISTRY needs a pre-Hopper GPU (sm_86 cubins, no PTX); got $GPU cc=$CAP" >&2
      exit 75
    fi
    ;;
  *)
    if [[ "$GPU" == *MIG* ]]; then
      echo "FAILED: $REGISTRY needs a full card, not a MIG slice; got $GPU" >&2
      exit 75
    fi
    ;;
esac

# Never inherit TMPDIR from the login environment: it points at shared GPFS that gets pruned
# mid-run. pi-HelixNovo caches every spectrum from the MGF, so size the request off the input.
MGF_GB=$(( SIZE / 1000000000 + 5 ))
REQUIRED_GB="$MGF_GB" BENCH_TMP_FALLBACK="$BENCH_TMP" source "$REPO/experiments/benchmark/select_tmpdir.sh" || exit 1
if [[ "$MODEL" == "helixnovo2" ]]; then
  export PIHELIXNOVO2_TMPDIR="$TMPDIR/pihelixnovo2/$SLURM_ARRAY_TASK_ID"
  mkdir -p "$PIHELIXNOVO2_TMPDIR"
fi

N_SPECTRA=$(grep -c '^BEGIN IONS' "$MGF")
echo "    mgf: $MGF ($N_SPECTRA spectra)"
echo "    raw: $RAW_OUT"
mkdir -p "$(dirname "$RAW_OUT")"

uv run python - "$REGISTRY" "$MGF" "$RAW_OUT" "$N_SPECTRA" <<'PY'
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
    print(f"published atomic PiHelixNovo2 output ({rows} rows)", flush=True)
    sys.exit(0)
cmd = build_run_command(model, mgf, out)
print("RUN:", cmd[-1][:200], flush=True)
sys.exit(subprocess.run(cmd).returncode)
PY
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "FAILED rc=$rc for $REGISTRY/$BENCH/$RAWBASE" >&2
  exit $rc
fi
if [[ ! -s "$RAW_OUT" ]]; then
  echo "FAILED: command succeeded but wrote no output: $RAW_OUT" >&2
  exit 1
fi

# The CSV baselines are dense exporters: one row per spectrum, or the position-to-spec_idx mapping
# in the adapter is meaningless. AdaNovo's mzTab legitimately omits spectra it could not decode.
if [[ "$MODEL" != "adanovo" ]]; then
  ROWS=$(( $(wc -l < "$RAW_OUT") - 1 ))
  if [[ "$ROWS" -ne "$N_SPECTRA" ]]; then
    echo "FAILED: $RAW_OUT has $ROWS rows but $MGF has $N_SPECTRA spectra" >&2
    exit 1
  fi
fi

uv run python -m experiments.immunopeptidomics.shared.hla_baselines adapt "$BENCH" "$MODEL" "$RAWBASE" || exit 1
echo "OK $REGISTRY/$BENCH/$RAWBASE"
