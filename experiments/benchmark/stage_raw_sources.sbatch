#!/bin/bash
# Stage one five-species cell species' source acquisitions into the suite, one array task each.
#
# CPU-only and purely I/O bound, so it belongs on p.hpcl94c per the cluster CoC ("never run CPU jobs
# on GPU partitions"). ~62 GiB total across the five species; the largest single species is
# Phaeodactylum at 16.5 GiB, and measured copy throughput on this pool is ~300 MB/s.
#
# Build the plan first, once, from the login node:
#   uv run python -m experiments.benchmark.stage_raw_sources resolve
# then submit with as many array indices as there are species:
#   sbatch --array=0-4%5 experiments/benchmark/stage_raw_sources.sbatch
#
# `stage` skips any file already present at the right size, so a requeued or re-submitted task
# resumes instead of recopying 16 GiB.
#SBATCH --job-name=stage_raw
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/stage_raw_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/stage_raw_%A_%a.err
set -euo pipefail

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO/pyproject.toml" ]] || { echo "REPO_ROOT must name the alphanovo repository root" >&2; exit 1; }
cd "$REPO"

# Species order is the plan's key order, which is the cell's sorted HDF order.
read -r -a SPECIES <<< "${BENCH_SPECIES:-Chromera_Velia Monodelphis_domestica N_crassa Oryzias_latipes Phaeodactylum_tricornutum}"
NAME=${SPECIES[$SLURM_ARRAY_TASK_ID]}

echo "[$(date +%H:%M:%S)] staging $NAME on $(hostname)"
uv run --frozen python -m experiments.benchmark.stage_raw_sources stage "$NAME"
echo "[$(date +%H:%M:%S)] done $NAME"
