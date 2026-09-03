#!/bin/bash
# Run a contiguous slice of the benchmark job matrix on MIG slices instead of whole H100s.
#
# Why: the main array requests `gpu:h100:1`, so it can only land on the four full-H100 nodes, which
# are shared and usually busy. `hpcl9101` carries 6 x h100_pcie_2g.20gb plus 16 x h100_pcie_1g.10gb
# and sits idle for long stretches -- it exists precisely for small jobs like these, where one
# stratum is at most 5,000 spectra.
#
# NOT every model belongs here. ModaNovo SIGFPEs on MIG and needs a full H100 (see PROVENANCE), and
# the batch-1024 HelixNovo variants are the most likely to exhaust 20 GB. Point this at the
# Casanovo-family models and check the first completions before widening the slice.
#
# There is no resume guard in `models/competitor_runner.py`, so the indices given here MUST be
# cancelled out of the main array first or the same (model, stratum) runs twice and the two
# writers race on one output path.
#SBATCH --job-name=bench_mig
#SBATCH --partition=p.hpcl91
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:h100_pcie_2g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/mig_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/mig_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
RUNTAG=${RUNTAG:-20260628}
# One job id per line, produced by `submit.py matrix`; the array index selects a line.
JOBLIST=${JOBLIST:-$BENCH/manifests/mig_jobs.txt}

cd "$REPO" || exit 1
JOB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBLIST")
if [[ -z "$JOB" ]]; then
  echo "no job at index $SLURM_ARRAY_TASK_ID in $JOBLIST" >&2
  exit 1
fi

echo "=== MIG dispatch $JOB on $(hostname) / ${CUDA_VISIBLE_DEVICES:-unset} ==="
uv run python -m experiments.benchmark.submit dispatch "$JOB" --runtag "$RUNTAG"
