#!/usr/bin/env bash
# Choose the fastest usable scratch directory and export TMPDIR pointing at a
# private subdirectory of it.
#
# Usage (source it, do not execute):
#   REQUIRED_GB=40 source experiments/benchmark/select_tmpdir.sh
#
# Sets TMPDIR and TMPDIR_TIER, creates the directory, and registers an EXIT trap
# that removes it. Returns non-zero if nothing satisfies REQUIRED_GB.
#
# Why this exists: the login environment exports TMPDIR=/fs/pool/pool-hartout/.tmp,
# which every SLURM job inherits through --export=ALL. That path is shared GPFS,
# tens of thousands of entries deep, and it gets pruned: on 2026-07-28 three
# PiHelixNovo tasks had their spectrum-cache HDF5 deleted underneath them and died
# on `PermissionError: [Errno 13]` after 81 minutes each.
#
# Measured on 2026-07-28, which is why the order below is what it is:
#   p.hpcl94c  /scratch  3.0 TB NVMe (xfs), per-user /scratch/$USER present
#   p.hpcl93   /tmp      128 GB xfs, 494 MB/s     (no /scratch)
#   p.hpcl91   /tmp       16 GB ext4, 428 MB/s    (no /scratch)
# SLURM advertises TmpDisk=4000 MB on every partition; that is stale, real /tmp is
# 16-128 GB. /tmp is xfs or ext4 here, NOT tmpfs, so it does not consume the job's
# memory allocation. Do not "optimize" this to /dev/shm, which is RAM and would.

REQUIRED_GB="${REQUIRED_GB:-10}"

_tmpdir_tag() {
  if [[ -n "${SLURM_ARRAY_JOB_ID:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "$SLURM_JOB_ID"
  else
    echo "$$"
  fi
}

_avail_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

# Ordered best-first: node-local NVMe, then node-local disk, then shared GPFS.
# The GPFS fallback is last because it is slow and shared, but it is unbounded, so
# it is the only option that always satisfies a large REQUIRED_GB.
_tmpdir_select() {
  local tag avail
  tag="$(_tmpdir_tag)"
  for base in "/scratch/$USER" /scratch /tmp; do
    [[ -d "$base" && -w "$base" ]] || continue
    avail="$(_avail_gb "$base")"
    [[ -n "$avail" && "$avail" -ge "$REQUIRED_GB" ]] || continue
    if mkdir -p "$base/tmp_$tag" 2>/dev/null; then
      TMPDIR="$base/tmp_$tag"
      TMPDIR_TIER="node-local ($base, ${avail}G free)"
      return 0
    fi
  done
  local shared="${BENCH_TMP_FALLBACK:-/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/tmp}"
  if mkdir -p "$shared/tmp_$tag" 2>/dev/null; then
    TMPDIR="$shared/tmp_$tag"
    TMPDIR_TIER="shared GPFS fallback (no node-local scratch with ${REQUIRED_GB}G)"
    return 0
  fi
  return 1
}

if _tmpdir_select; then
  export TMPDIR TMPDIR_TIER
  # shellcheck disable=SC2064
  trap "rm -rf '$TMPDIR'" EXIT
  echo "TMPDIR=$TMPDIR  [$TMPDIR_TIER]"
else
  echo "select_tmpdir: no writable scratch with ${REQUIRED_GB}G available" >&2
  return 1 2>/dev/null || exit 1
fi
