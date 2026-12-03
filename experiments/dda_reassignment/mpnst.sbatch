#!/bin/bash
#SBATCH --partition=p.hpcl94c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=output/dda_reassignment/mpnst_dda/%x_%j.log
set -euo pipefail
umask 077
arm=${1:?reference or extended}
cd "${SLURM_SUBMIT_DIR:?}"
out="$PWD/output/dda_reassignment/mpnst_dda"
[[ "$arm" == reference || "$arm" == extended ]]
mkdir "$out/$arm"
scratch=$(mktemp -d "/scratch/mpnst-$SLURM_JOB_ID-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/tmp" "$scratch/cache"
export TMPDIR="$scratch/tmp" UV_CACHE_DIR="$out/../cache/uv" XDG_CACHE_HOME="$scratch/cache" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
status=0
srun --cpu-bind=cores uv run --locked --no-sync python -m experiments.dda_reassignment.mpnst run "$arm" "$scratch" || status=$?
stage="$scratch/$arm"
# Keep the search logs for diagnosis; the scratch directory is removed on exit.
for f in fragpipe.log dda_search.log; do
  if [[ -f "$stage/$f" ]]; then cp "$stage/$f" "$out/$arm/"; fi
done
if [[ "$status" -ne 0 ]]; then exit "$status"; fi
mkdir "$out/$arm/humanp1_dda"
cp "$stage/humanp1_dda/psm.tsv" "$out/$arm/humanp1_dda/"
