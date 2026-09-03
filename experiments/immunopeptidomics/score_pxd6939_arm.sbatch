#!/bin/bash
#SBATCH -J hla_score
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH --nice=10000
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/logs/hla_score_%j.log
# Score one arm of one PXD006939 HLA class against the search-engine ground truth.
#
# CPU-only and purely I/O plus edit distance, so it belongs on p.hpcl94c per the cluster CoC
# ("never run CPU jobs on GPU partitions").
#
# Usage: sbatch --export=ALL,CLS=I,ARM=predictions_... ,OUT_PREFIX=/path/prefix score_pxd6939_arm.sbatch
set -euo pipefail

: "${CLS:?set CLS to I or II}"
: "${ARM:?set ARM to the prediction subdirectory}"
: "${OUT_PREFIX:?set OUT_PREFIX to the output path prefix}"

IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite

case "$CLS" in
  I) BENCH=$IMMUNO/pxd6939_hla1_bench; GT=pxd6939_hla1_gt.parquet ;;
  II) BENCH=$IMMUNO/pxd6939_bench; GT=pxd6939_gt.parquet ;;
  *) echo "CLS must be I or II, got '$CLS'" >&2; exit 64 ;;
esac

mkdir -p "$(dirname "$OUT_PREFIX")" "$IMMUNO/logs"
cd "$REPO"
uv run python experiments/immunopeptidomics/shared/eval.py "$BENCH/$ARM" "$BENCH/$GT" "$OUT_PREFIX"
