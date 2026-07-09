#!/bin/bash
#SBATCH -J px1_hdf
#SBATCH -p p.hpcl94c
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench/logs/hdf_%A.log
# Build AlphaNovo inference HDFs from the already-parsed PXD006939 HLA-I mzML (the raw->mzML step of the
# AlphaNovo run succeeded; only the stale convert_generic HDF path failed). Resumable (skips built HDFs).
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/logo-plot-pipeline
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench
export TQDM_DISABLE=1
uv run python experiments/immunopeptidomics/hla_2/build_hdfs.py "$BENCH/mzml/*.mzML" "$BENCH/hdf"
echo "HDFs: $(ls "$BENCH"/hdf/*.hdf 2>/dev/null | wc -l)"
