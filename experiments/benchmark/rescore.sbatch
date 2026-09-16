#!/bin/bash
# Rescore one (model, cell) pair: metrics CSV + per-PSM export.
#
# Reads $BENCH/manifests/rescore.tsv as an array index, one MODEL \t CELL per
# line. Both artifacts are regenerated unconditionally: scoring bypasses the
# provenance reuse check, and the PSM export overwrites its prior output.
#
# CPU-only work, so it belongs on p.hpcl94c per the cluster CoC ("never run CPU
# jobs on GPU partitions"). No GPU is requested and none is used.
#SBATCH --job-name=rescore
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
# Two live samples used 6.2-6.3 logical CPUs per task; four physical cores map
# to eight logical CPUs on p.hpcl94c, preserving headroom without idling half.
# Sized from measured peak RSS, not guessed. Every registered cell peaks at
# 1.4-12 GB, so 32G carries ~2.5x headroom and is the right default: a blanket
# 192G reserved 1.7 TB across a 10-task array that never touched 150 GB, which on
# a shared partition blocks other users' jobs against memory nobody is using.
# The retired 2.2-2.8M-spectrum nine_v1 cells were the exception at 87-91 GB;
# re-measure before assuming any future cell of that size fits the default.
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rescore_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rescore_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST="${RESCORE_MANIFEST:-$BENCH/manifests/rescore.tsv}"
# Share provenance digests with every other suite job: the MGFs are immutable
# and re-hashing them costs minutes per run.
export BENCHMARK_HASH_CACHE="${BENCHMARK_HASH_CACHE:-$BENCH/cache/file_digests.sqlite}"

cd "$REPO" || exit 1

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [[ -z "$line" ]]; then
  echo "no manifest row at index $SLURM_ARRAY_TASK_ID" >&2
  exit 1
fi
IFS=$'\t' read -r MODEL CELL <<<"$line"

echo "=== rescore $MODEL / $CELL on $(hostname) ==="

uv run python - "$MODEL" "$CELL" <<'PY'
import sys

from experiments.benchmark import export_psm
from experiments.benchmark.registry import load_datasets, load_models
from experiments.benchmark.score import score_competitor
from experiments.benchmark.score_alphanovo_subset import load_alphabet_contract, score_prediction_directory
from experiments.benchmark.staging import bench_root, metrics_path, prediction_dir

model_name, cell_key = sys.argv[1], sys.argv[2]
model = load_models("experiments/benchmark/config/models.yaml")[model_name]
cell = load_datasets("experiments/benchmark/config/datasets.yaml")[cell_key]
root = bench_root("20260628")

predictions = prediction_dir(root, model.name, cell.key)
if model.kind == "alphanovo":
    if cell.hdf_dir is None:
        raise ValueError(f"{model.name}/{cell.key} requires HDF references for scoring")
    contract = model.alphabet_contract_for(cell.key)
    if contract is None:
        raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
    alphabet = load_alphabet_contract(contract)
    counts = score_prediction_directory(predictions, cell.hdf_dir, alphabet)
    print(f"per-species metrics -> {sum(counts.values())} spectra", flush=True)
else:
    out = metrics_path(root, f"{model.name}_{cell.key}")
    score_competitor(model, cell, predictions, out, force=True)
    print(f"metrics -> {out}", flush=True)

export_psm.main(model.name, cell.key)
print("psm export done", flush=True)
PY
rc=$?

if [[ $rc -ne 0 ]]; then
  echo "FAILED rc=$rc for $MODEL/$CELL" >&2
  exit $rc
fi
echo "OK $MODEL/$CELL"
