#!/bin/bash
#SBATCH -J hla_cmp
#SBATCH -p p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 4:00:00
#SBATCH --nice=10000
#SBATCH -o /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/logs/hla_cmp_%j.log
# Compare the joint-bidirectional arm against the incumbent on both PXD006939 HLA classes.
#
# Guards coverage before scoring. A dependency only proves the array's tasks exited zero, not that
# every run produced a complete prediction file, and a comparison computed over 88 of 91 runs would
# read as a model difference rather than as missing data. Every manifest row must be present with
# exactly its spectrum count, or this refuses to score.
set -euo pipefail

IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
MANIFEST=$IMMUNO/pxd6939_mleb_runs.tsv
ARM=${ARM:-predictions_alphanovo_joint_bidirectional}
OUT_DIR=${OUT_DIR:?set OUT_DIR to the comparison output directory}

missing=0
short=0
while IFS=$'\t' read -r cls rawbase hdf nspec; do
  case "$cls" in
    I) bench=$IMMUNO/pxd6939_hla1_bench ;;
    II) bench=$IMMUNO/pxd6939_bench ;;
    *) echo "unknown hla_class '$cls'" >&2; exit 64 ;;
  esac
  csv=$bench/$ARM/${rawbase}_predictions.csv
  if [[ ! -s "$csv" ]]; then
    echo "missing: $csv" >&2
    missing=$((missing + 1))
    continue
  fi
  rows=$(($(wc -l <"$csv") - 1))
  if [[ "$rows" -ne "$nspec" ]]; then
    echo "short: $rawbase has $rows rows, manifest says $nspec" >&2
    short=$((short + 1))
  fi
done < <(tail -n +2 "$MANIFEST")

if [[ "$missing" -ne 0 || "$short" -ne 0 ]]; then
  echo "coverage check failed: $missing missing, $short short; refusing to score" >&2
  exit 65
fi
echo "coverage check passed: all 91 runs present at their manifest spectrum count"

mkdir -p "$OUT_DIR" "$IMMUNO/logs"
cd "$REPO"
uv run python -m experiments.immunopeptidomics.compare_pxd6939_arms --out-dir "$OUT_DIR" --new-arm "$ARM"
