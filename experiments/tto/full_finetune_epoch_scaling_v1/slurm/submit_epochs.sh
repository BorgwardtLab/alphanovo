#!/usr/bin/bash

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORKTREE=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
BATCH_ROOT=/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition
OUTPUT_ROOT=$BATCH_ROOT/full_finetune_epoch_scaling_v1
cd "$WORKTREE"

FIT_JOB_ID=$(sbatch --parsable \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/fit_epochs.sbatch)
SMOKE_JOB_ID=$(sbatch --parsable \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/smoke_inference_fa2.sbatch)
INFERENCE_JOB_ID=$(sbatch --parsable \
  --dependency="afterok:$FIT_JOB_ID:$SMOKE_JOB_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/infer_epochs.sbatch)
UNION_JOB_ID=$(sbatch --parsable \
  --dependency="afterok:$INFERENCE_JOB_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/build_union.sbatch)
SPECLIB_JOB_ID=$(sbatch --parsable \
  --dependency="afterok:$UNION_JOB_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/generate_speclib.sbatch)
DIA_SUBMIT_JOB_ID=$(sbatch --parsable \
  --dependency="afterok:$SPECLIB_JOB_ID" \
  experiments/tto/full_finetune_epoch_scaling_v1/slurm/submit_searches.sbatch)
printf 'fit_job_id=%s\nfa2_smoke_job_id=%s\ninference_job_id=%s\nunion_job_id=%s\nspeclib_job_id=%s\ndia_submit_job_id=%s\n' \
  "$FIT_JOB_ID" "$SMOKE_JOB_ID" "$INFERENCE_JOB_ID" "$UNION_JOB_ID" \
  "$SPECLIB_JOB_ID" "$DIA_SUBMIT_JOB_ID" > "$OUTPUT_ROOT/epoch_8condition_job_chain.txt"
printf 'fit_job_id=%s fa2_smoke_job_id=%s inference_job_id=%s union_job_id=%s speclib_job_id=%s dia_submit_job_id=%s\n' \
  "$FIT_JOB_ID" "$SMOKE_JOB_ID" "$INFERENCE_JOB_ID" "$UNION_JOB_ID" \
  "$SPECLIB_JOB_ID" "$DIA_SUBMIT_JOB_ID"
