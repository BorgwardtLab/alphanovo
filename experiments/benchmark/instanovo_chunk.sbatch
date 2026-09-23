#!/bin/bash
# Resumable per-chunk InstaNovo/InstaNovo+ inference.
#
# Build the manifest with `python -m experiments.benchmark.instanovo_chunk
# build-manifest`, then submit one-indexed rows with an explicit concurrency cap.
#SBATCH --job-name=insta-chunk
#SBATCH --partition=p.hpcl91
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100_pcie_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=07:45:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/insta_chunk_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/insta_chunk_%A_%a.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST=${1:?usage: instanovo_chunk.sbatch MANIFEST}
TASK_ID=${SLURM_ARRAY_TASK_ID:?submit as a one-indexed array}
: "${INSTANOVO_KNAPSACK_PATH:?export INSTANOVO_KNAPSACK_PATH to the selected cache directory}"

export PATH="/fs/home/hartout/.pixi/bin:$PATH"
cd "$REPO"

line=$(sed -n "$((TASK_ID + 1))p" "$MANIFEST")
if [[ -z "$line" ]]; then
  echo "no chunk manifest row for task $TASK_ID" >&2
  exit 1
fi
IFS=$'\t' read -r MODEL ACCELERATOR_PROFILE CELL SPECIES SOURCE_MGF SOURCE_SPECTRA CHUNK_INDEX CHUNK_COUNT START_BYTE END_BYTE CHUNK_SPECTRA PADDING_SPECTRA CHUNK_OUTPUT FINAL_OUTPUT BATCH_SIZE SEED RUNTIME_KEY <<<"$line"
if [[ "$MODEL" != "InstaNovo" && "$MODEL" != "InstaNovo+" ]]; then
  echo "unsupported chunk model: $MODEL" >&2
  exit 1
fi
if [[ "$MODEL" == "InstaNovo" && "$BATCH_SIZE" -ne 128 ]]; then
  echo "InstaNovo chunk manifest must use the production batch size 128" >&2
  exit 1
fi

GPU_LAYOUT=$(nvidia-smi -L)
case "$ACCELERATOR_PROFILE" in
  h100)
    if [[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]]; then
      echo "expected a full H100, got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" >&2
      exit 75
    fi
    ;;
  h100_pcie_1g.10gb)
    if [[ "${CUDA_VISIBLE_DEVICES:-}" != MIG-* || "$GPU_LAYOUT" != *"MIG 1g.10gb"* ]]; then
      echo "expected a 1g.10gb H100 MIG slice; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" >&2
      exit 75
    fi
    ;;
  *)
    echo "unsupported accelerator profile: $ACCELERATOR_PROFILE" >&2
    exit 75
    ;;
esac

if uv run --offline --frozen --no-sync python -m experiments.benchmark.instanovo_chunk validate-output "$MANIFEST" "$TASK_ID"; then
  exit 0
fi

CHUNK_BYTES=$((END_BYTE - START_BYTE))
REQUIRED_GB=$((CHUNK_BYTES / 1000000000 + 5)) BENCH_TMP_FALLBACK="$BENCH/tmp" source "$REPO/experiments/benchmark/select_tmpdir.sh"
LOCAL_MGF="$TMPDIR/$SPECIES.mgf"
LOCAL_OUTPUT="$TMPDIR/prediction.csv"
uv run --offline --frozen --no-sync python -m experiments.benchmark.instanovo_chunk extract "$MANIFEST" "$TASK_ID" "$LOCAL_MGF"

export INSTANOVO_SEED="$SEED"

if [[ "$MODEL" == "InstaNovo+" ]]; then
  export INSTANOVO_PREDICT_BATCH_SIZE="$BATCH_SIZE"
else
  unset INSTANOVO_PREDICT_BATCH_SIZE || true
fi

uv run --offline --frozen --no-sync python - "$MODEL" "$LOCAL_MGF" "$LOCAL_OUTPUT" <<'PY'
import subprocess
import sys
from pathlib import Path

from experiments.benchmark.models.competitor_runner import build_run_command
from experiments.benchmark.registry import CFG, load_models

model_name, mgf, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
model = load_models(CFG / "models.yaml")[model_name]
command = build_run_command(model, mgf, output)
print("RUN:", command[-1][:200], flush=True)
sys.exit(subprocess.run(command).returncode)
PY

uv run --offline --frozen --no-sync python -m experiments.benchmark.instanovo_chunk publish-output "$MANIFEST" "$TASK_ID" "$LOCAL_OUTPUT"
echo "OK $MODEL/$CELL/$SPECIES chunk $((CHUNK_INDEX + 1))/$CHUNK_COUNT -> $CHUNK_OUTPUT ($CHUNK_SPECTRA rows)"
