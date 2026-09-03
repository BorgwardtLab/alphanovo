#!/bin/bash
# Re-run benchmark job ids that failed for environment or hardware reasons, not model reasons.
#
# Two failure modes this exists to clear, both found on the 2026-08-20 ptm_holdout campaign:
#
#   * PiHelixNovo2 exits 64 ("PIHELIXNOVO2_TMPDIR is required") under ANY generic driver. The
#     `submit.py`-generated script never sets that variable -- only the dedicated
#     `submit_helixnovo2.py` does. It is an environment gap, not a GPU one, so the model runs fine
#     here once the temp dir is provisioned the way `reinference.sbatch` does it.
#   * InstaNovo+ dies with SIGFPE on MIG slices, the same way PROVENANCE records for ModaNovo.
#     Retrying on a whole GPU is the fix; there is nothing to debug in the model.
#
# TMPDIR is never inherited from the login environment: it points at shared GPFS that gets pruned
# mid-run. select_tmpdir.sh prefers node-local NVMe and registers its own cleanup trap.
#SBATCH --job-name=bench_retry
#SBATCH --partition=p.hpcl91,p.hpcl94g,p.hpcl93
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/retry_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/retry_%A_%a.err
set -uo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
RUNTAG=${RUNTAG:-20260628}
JOBLIST=${JOBLIST:-$BENCH/manifests/retry_jobs.txt}

cd "$REPO" || exit 1
JOB=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBLIST")
if [[ -z "$JOB" ]]; then
  echo "no job at index $SLURM_ARRAY_TASK_ID in $JOBLIST" >&2
  exit 1
fi
MODEL=${JOB%%:*}
SPECIES=${JOB##*:}
MGF="$BENCH/curated/ptm_holdout_v083/mgf/$SPECIES.mgf"
SIZE=$(stat -c %s "$MGF" 2>/dev/null || echo 0)

REQUIRED_GB=$(( SIZE / 1000000000 + 5 ))
REQUIRED_GB="$REQUIRED_GB" BENCH_TMP_FALLBACK="$BENCH/tmp" source "$REPO/experiments/benchmark/select_tmpdir.sh" || exit 1
if [[ "$MODEL" == "PiHelixNovo2" ]]; then
  export PIHELIXNOVO2_TMPDIR="$TMPDIR/pihelixnovo2/$SLURM_ARRAY_TASK_ID"
  mkdir -p "$PIHELIXNOVO2_TMPDIR"
fi

echo "=== retry $JOB on $(hostname) (tmpdir tier ${TMPDIR_TIER:-?}) ==="
uv run python -m experiments.benchmark.submit dispatch "$JOB" --runtag "$RUNTAG"
