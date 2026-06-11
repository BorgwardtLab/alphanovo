#!/bin/bash
# Full-depth re-run of the matching -> report -> region pipeline plus the caveat
# analyses, written to a SEPARATE results dir so the canonical 50k outputs are kept
# for side-by-side comparison. Runs after the IgBLAST array (SLURM dependency).
#   05 match -> 06 cRAP screen -> 07 report -> 08 CDR/region overlap
#   12 depth rarefaction (caveat 1)   13 matching nulls (caveat 3)
#SBATCH --job-name=pbcr_caveat_fulldepth
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=5900M
#SBATCH --time=12:00:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/caveat_fulldepth_%j.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_fulldepth/caveat_fulldepth_%j.err

set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
EXP="$REPO/experiments/plasma_bcr"
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
RESULTS_CANON="$OUT/results"
RESULTS_FD="$OUT/results_fulldepth"

mkdir -p "$RESULTS_FD"
# Seed the depth-independent step 01-03 outputs (de novo candidates + report base)
# that the matching pipeline reads; everything else is regenerated at full depth.
cp -f "$RESULTS_CANON/peptides_classified.parquet" "$RESULTS_FD/"
cp -f "$RESULTS_CANON/REPORT.md" "$RESULTS_FD/"

export PLASMA_BCR_RESULTS_DIR="$RESULTS_FD"
export PLASMA_BCR_IGBLAST_DIR="$OUT/igblast_fulldepth"
export PATH="$EXP/.pixi/envs/default/bin:$PATH"   # blastp for step 06

cd "$REPO"
echo "host=$(hostname) start=$(date -Is) results=$RESULTS_FD igblast=$PLASMA_BCR_IGBLAST_DIR"

echo "=== 05 match peptides to full-depth repertoires ==="
uv run python experiments/plasma_bcr/05_match_peptides_to_bcr.py
echo "=== 06 cRAP contaminant screen ==="
uv run python experiments/plasma_bcr/06_local_blast.py --threads "${SLURM_CPUS_PER_TASK}"
echo "=== 07 final report ==="
uv run python experiments/plasma_bcr/07_final_report.py
echo "=== 08 CDR/region overlap (caveat 4: IGH CDR3 count at full depth) ==="
uv run python experiments/plasma_bcr/08_cdr_overlap.py

echo "=== 12 depth rarefaction (caveat 1) ==="
uv run python experiments/plasma_bcr/12_depth_rarefaction.py
echo "=== 13 matching nulls (caveat 3) ==="
uv run python experiments/plasma_bcr/13_matching_null.py --n-shuffles 200 --workers "${SLURM_CPUS_PER_TASK}"

echo "done end=$(date -Is)"
