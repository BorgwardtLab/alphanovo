#!/bin/bash
#SBATCH -J xconv
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 03:00:00
set -euo pipefail
cd "$REPO"
export TQDM_DISABLE=1
D=experiments/immunopeptidomics/hla_2
SHARED=experiments/immunopeptidomics/shared
uv run python "$SHARED/convert_slice.py" "$HDF_DIR" "$MGF_DIR" "$GT" "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_COUNT" "${HLA_COHORT:?set the frozen cohort JSON path}"
