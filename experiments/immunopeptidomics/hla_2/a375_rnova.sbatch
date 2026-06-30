#!/bin/bash
# A375 HLA-I: RNovA (multi-GPU sharded, no eval -- a375_finalize adapts the seq001fdr output).
#SBATCH -J a375rn
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=192G
#SBATCH -t 18:00:00
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
W=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai
NGPU=${SLURM_GPUS_ON_NODE:-4}
export PATH=/fs/pool/pool-hartout/venvs/rnova/bin:$PATH
echo "=== RNovA A375 ($NGPU GPUs) $(date) ==="
bash "$REPO/$D/rnova_sharded.sh" "$W/mgf" false 5 "$NGPU"
echo "A375 RNOVA DONE $(date)"
