#!/bin/bash
# Run one RNovA stage range. CPU stages: submit with no --gres on p.hpcl94c. GPU stages (2,5):
# submit with --gres=gpu:...:N on a GPU partition and RN_NGPU=N. Driven by env:
#   RN_DIR (mgf dir), FROM_STAGE, TO_STAGE, RN_NGPU (0 for CPU stages).
#SBATCH -J rnstage
#SBATCH -N 1
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH
: "${RN_DIR:?set RN_DIR}"; : "${FROM_STAGE:?set FROM_STAGE}"; : "${TO_STAGE:?set TO_STAGE}"
NGPU=${RN_NGPU:-0}
echo "=== RNovA staged ${FROM_STAGE}-${TO_STAGE} on ${RN_DIR} (ngpu=${NGPU}) $(date) ==="
bash "$REPO/$D/rnova_staged.sh" "$RN_DIR" false 5 "$NGPU"
echo "=== stage ${FROM_STAGE}-${TO_STAGE} wrapper done $(date) ==="
