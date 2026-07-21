#!/usr/bin/bash

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORKTREE=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
cd "$WORKTREE"

FIT_JOB_ID=$(sbatch --parsable \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/fit_epochs.sbatch)
INFERENCE_JOB_ID=$(sbatch --parsable \
  --dependency="afterok:$FIT_JOB_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/infer_epochs.sbatch)
printf 'fit_job_id=%s\ninference_job_id=%s\n' \
  "$FIT_JOB_ID" "$INFERENCE_JOB_ID" > "$OUTPUT_ROOT/epoch_job_chain.txt"
printf 'fit_job_id=%s inference_job_id=%s\n' \
  "$FIT_JOB_ID" "$INFERENCE_JOB_ID"
