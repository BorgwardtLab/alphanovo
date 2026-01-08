#!/usr/bin/env bash
# DEPRECATED: Use scripts/train_slurm.sh instead
# This file is kept for backward compatibility

echo "WARNING: training_functions.sh is deprecated. Use train_slurm.sh directly."

# Resolve the script directory properly for SLURM jobs
# ALPHANOVO_PROJECT_DIR is exported by scheduler_tests.sh
# SLURM_SUBMIT_DIR is set by SLURM itself
PROJECT_DIR="${ALPHANOVO_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
exec "${PROJECT_DIR}/scripts/train_slurm.sh" "$@"
