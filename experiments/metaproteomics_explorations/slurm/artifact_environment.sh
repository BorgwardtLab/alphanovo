#!/bin/bash
# Source in the job shell, which must remain alive until its children exit.
SHARED_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping
export LOG_ROOT="${LOG_ROOT:-$SHARED_ROOT/logs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SHARED_ROOT/cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$XDG_CACHE_HOME/uv}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$XDG_CACHE_HOME/numba}"
export SQLITE_TMPDIR="${SQLITE_TMPDIR:-$SHARED_ROOT/tmp}"
mkdir -p "$LOG_ROOT" "$XDG_CACHE_HOME" "$UV_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$SQLITE_TMPDIR"
# Python forkserver closes arbitrary inherited descriptors. Name the living job
# shell explicitly instead: all children access its open directory descriptor.
# /proc/<pid>/fd/9 keeps socket names short without a worktree symlink or /tmp.
# srun users must stay on this job shell's node; do not exec away this shell.
mkdir -p "${TMPDIR:-$SHARED_ROOT/tmp}"
exec 9<"${TMPDIR:-$SHARED_ROOT/tmp}"
export TMPDIR="/proc/$BASHPID/fd/9"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1
