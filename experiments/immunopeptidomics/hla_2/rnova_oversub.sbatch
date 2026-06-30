#!/bin/bash
# One node of an oversubscribed multi-node RNovA SeqFiller. Env: RN_DIR, RN_NGPU, N_JOBS, JOB_IDX,
# PROCS_PER_GPU. Runs PROCS_PER_GPU batch=1 processes per GPU (correctness-neutral, ~2.5x throughput).
#SBATCH -J rnov
#SBATCH -N 1
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH
: "${RN_DIR:?}"; : "${N_JOBS:?}"; : "${JOB_IDX:?}"
NGPU=${RN_NGPU:-4}; export PROCS_PER_GPU=${PROCS_PER_GPU:-4}
echo "=== RNovA oversub node ${JOB_IDX}/${N_JOBS} ppg=${PROCS_PER_GPU} ngpu=${NGPU} on ${RN_DIR} $(date) ==="
bash "$REPO/$D/rnova_seqfill_oversub.sh" "$RN_DIR" false 5 "$NGPU"
echo "=== oversub node ${JOB_IDX}/${N_JOBS} done $(date) ==="
