#!/bin/bash -l
set -euo pipefail
umask 0007

: "${REPO:?set the repository root}"
: "${SEARCH_RUNNER:?set the provenance-validating search runner}"
: "${SEARCH_CONFIG:?set the immutable search specification}"
: "${SLURM_CPUS_PER_TASK:?submit with an explicit physical-core allocation}"

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SAGE_LOG=info,sage_core::database=trace RUST_BACKTRACE=1
# Rust worker stacks are independent of the shell's main-thread stack limit.
export RUST_MIN_STACK=67108864
ulimit -s 65536
printf 'Sage runtime: RUST_MIN_STACK=%s bytes; main stack limit=%s KiB; physical workers=%s\n' \
    "$RUST_MIN_STACK" "$(ulimit -s)" "$SLURM_CPUS_PER_TASK"

exec "$REPO/.venv/bin/python3" "$SEARCH_RUNNER" "$SEARCH_CONFIG"
