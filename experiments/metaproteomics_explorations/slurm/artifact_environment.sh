#!/bin/bash
# Source in the job shell, which must remain alive until its children exit.
SHARED_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations_anchor_mapping
export LOG_ROOT="${LOG_ROOT:-$SHARED_ROOT/logs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SHARED_ROOT/cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$XDG_CACHE_HOME/uv}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$XDG_CACHE_HOME/numba}"
mkdir -p "$LOG_ROOT" "$XDG_CACHE_HOME" "$UV_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
METAPROTEOMICS_SCRATCH_DIR=$(mktemp -d "${METAPROTEOMICS_SCRATCH_ROOT:-/tmp}/metaproteomics.${SLURM_JOB_ID:-local}.XXXXXX")
chmod 700 "$METAPROTEOMICS_SCRATCH_DIR"
# Python forkserver closes arbitrary inherited descriptors. Name the living job
# shell explicitly instead: all children access its open directory descriptor.
# /proc/<pid>/fd/9 keeps socket names short while retaining private node scratch.
# srun users must stay on this job shell's node; do not exec away this shell.
exec 9<"$METAPROTEOMICS_SCRATCH_DIR"
export TMPDIR="/proc/$BASHPID/fd/9"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PYTHONDONTWRITEBYTECODE=1
