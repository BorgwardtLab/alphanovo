#!/bin/bash
# Run several benchmark strata concurrently inside ONE GPU allocation.
#
# Why this exists: RNoVA asks for a whole H100 and 16 CPUs per stratum, and measurement says it uses
# almost none of it. Probed live on hpcl9103 mid-run (`nvidia-smi` via `srun --overlap`):
#
#   GPU memory   1,358 MiB of 81,559 MiB   1.7%
#   GPU compute  26% utilisation
#   CPU          one python at 100%, i.e. ~1 core of the 16 requested
#
# One stratum per card therefore idles ~74% of the GPU and ~15 cores. Packing PACK_SIZE strata into a
# single allocation and running them in parallel against the same device recovers that: 4 concurrent
# instances is where 26% utilisation reaches saturation, and 4 x 1.3 GB is nowhere near the 80 GB
# limit. The MIG evidence agrees from the other direction -- a 20 GB 2g slice runs one instance
# comfortably while the 9.75 GB 1g slice OOMs, so the true working set sits between those.
#
# Failure isolation: each stratum runs in its own process and its own log. One stratum raising the
# stage-4 n-gram RuntimeError must not take its co-tenants down, so the wrapper records each exit
# code independently and fails only if EVERY packed stratum failed. A partially failed pack is
# normal for RNoVA -- above-floor strata still fail when the FDR-retained count is too small.
#
# Double-run hazard: `models/competitor_runner.py` has no resume guard, so the strata listed here
# MUST already have been cancelled out of any other array. Two writers on one output path corrupt it.
#SBATCH --job-name=bench_packed
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/packed_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/packed_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
RUNTAG=${RUNTAG:-20260628}
PACK_SIZE=${PACK_SIZE:-4}
JOBLIST=${JOBLIST:?set JOBLIST to a file of one job id per line}

cd "$REPO" || exit 1

# `sbatch` propagates the submitter's environment, so a submission made from a shell with the repo
# .venv active exports VIRTUAL_ENV and puts .venv/bin first on PATH. Inside `pixi run ... bash -lc`
# that shadows the pixi environment's interpreter, RNovA.sh's bare `python` resolves to the pyenv
# shim, and every task dies at Step 1/6 with "pyenv: version 3.13 is not installed". This is a
# submitter-environment bug that presents as a hardware failure: it killed all 16 tasks of an
# earlier array. Strip it here rather than relying on how the job was submitted.
unset VIRTUAL_ENV
PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '/\.venv/bin$' | paste -sd:)
export PATH

# This task owns lines [start, start+PACK_SIZE) of the joblist, 1-indexed for sed.
start=$((SLURM_ARRAY_TASK_ID * PACK_SIZE + 1))
end=$((start + PACK_SIZE - 1))
mapfile -t JOBS < <(sed -n "${start},${end}p" "$JOBLIST")

if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "no jobs in lines ${start}-${end} of ${JOBLIST}" >&2
  exit 1
fi

# TMPDIR is never inherited from the login environment: it points at shared GPFS that gets pruned
# mid-run. select_tmpdir.sh prefers node-local NVMe and registers its own cleanup trap.
#
# PiHelixNovo2 exits 64 ("PIHELIXNOVO2_TMPDIR is required") under ANY generic driver, because only
# the dedicated submit_helixnovo2.py sets that variable. It is an environment gap, not a GPU one:
# without this block every PiHelixNovo2 task here dies instantly, which is exactly what happened
# on the first run of the 20 small strata. Each packed job gets its own subdirectory so co-tenants
# in the same allocation cannot collide on one scratch path.
largest=0
for job in "${JOBS[@]}"; do
  candidate="$BENCH/curated/ptm_holdout_v083_full/mgf/${job##*:}.mgf"
  size=$(stat -c %s "$candidate" 2>/dev/null || echo 0)
  (( size > largest )) && largest=$size
done
REQUIRED_GB=$(( largest / 1000000000 + 5 )) BENCH_TMP_FALLBACK="$BENCH/tmp" \
  source "$REPO/experiments/benchmark/select_tmpdir.sh" || exit 1

echo "=== packed dispatch on $(hostname), device ${CUDA_VISIBLE_DEVICES:-unset} ==="
printf '  %s\n' "${JOBS[@]}"

declare -a PIDS=()
for job in "${JOBS[@]}"; do
  stratum=${job##*:}
  if [[ ${job%%:*} == "PiHelixNovo2" ]]; then
    export PIHELIXNOVO2_TMPDIR="$TMPDIR/pihelixnovo2/${SLURM_ARRAY_TASK_ID}_${stratum}"
    mkdir -p "$PIHELIXNOVO2_TMPDIR"
  fi
  uv run python -m experiments.benchmark.submit dispatch "$job" --runtag "$RUNTAG" \
    >"$BENCH/logs/packed_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${stratum}.out" \
    2>"$BENCH/logs/packed_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${stratum}.err" &
  PIDS+=("$!")
  echo "  launched $stratum as pid $!"
done

failures=0
for index in "${!PIDS[@]}"; do
  if wait "${PIDS[$index]}"; then
    echo "exit=0 stratum=${JOBS[$index]##*:}"
  else
    rc=$?
    echo "exit=$rc stratum=${JOBS[$index]##*:}"
    failures=$((failures + 1))
  fi
done

echo "=== pack complete: $((${#JOBS[@]} - failures))/${#JOBS[@]} succeeded ==="
# A stratum-level RuntimeError is an expected RNoVA outcome, not an infrastructure fault. Only a
# wholesale failure means the allocation itself was bad and is worth surfacing to SLURM.
if [[ $failures -eq ${#JOBS[@]} ]]; then
  exit 1
fi
exit 0
