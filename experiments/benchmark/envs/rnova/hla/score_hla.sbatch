#!/bin/bash
# Score faithful-RNoVA HLA predictions vs the MSFragger search (psm.tsv).
# CPU-only (single-threaded, memory-bound). Queue only after every prediction task succeeds:
#   EXPECTED_MANIFEST=/path/to/expected_predictions.txt \
#     sbatch --dependency=afterok:<pred_jobid> --export=ALL,EXPECTED_MANIFEST score_hla.sbatch
#SBATCH --job-name=rnova_hla_score
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --nice=0
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions/logs/score_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions/logs/score_%j.err
set -euo pipefail

# SLURM spools the batch script to the node, so BASH_SOURCE/$0 do NOT point at the repo.
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite}"
EXPECTED_MANIFEST="${EXPECTED_MANIFEST:?set EXPECTED_MANIFEST to the pre-submission prediction manifest}"
cd "$REPO"
uv run python "$REPO/experiments/benchmark/envs/rnova/hla/score_hla_search.py" \
  --manifest "$EXPECTED_MANIFEST"
