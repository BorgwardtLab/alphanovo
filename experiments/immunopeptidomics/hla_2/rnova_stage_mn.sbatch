#!/bin/bash
# One node of a multi-node RNovA SeqFiller (Step 5). Submit N_JOBS copies with JOB_IDX=0..N_JOBS-1;
# each handles the global file subset (idx % N_JOBS == JOB_IDX), resumable (skips done seq.csv), so
# they split one dataset's files with no collision. Env: RN_DIR, FROM_STAGE, TO_STAGE, RN_NGPU,
# N_JOBS, JOB_IDX. (batch=1 mandatory -- batching degrades RNovA, verified against ground truth.)
#SBATCH -J rnmn
#SBATCH -N 1
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH
: "${RN_DIR:?}"; : "${FROM_STAGE:?}"; : "${TO_STAGE:?}"; : "${N_JOBS:?}"; : "${JOB_IDX:?}"
NGPU=${RN_NGPU:-4}
echo "=== RNovA mn staged ${FROM_STAGE}-${TO_STAGE} node ${JOB_IDX}/${N_JOBS} on ${RN_DIR} (ngpu=${NGPU}) $(date) ==="
bash "$REPO/$D/rnova_staged_mn.sh" "$RN_DIR" false 5 "$NGPU"
echo "=== mn node ${JOB_IDX}/${N_JOBS} done $(date) ==="
