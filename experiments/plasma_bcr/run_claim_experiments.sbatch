#!/bin/bash
# Claim-strengthening add-on experiments E3 (fragment evidence), E4 (clonal lineage)
# and E5 (human contaminant screen), one array task per AlphaNovo model variant so all
# four run concurrently. The heavy E2 per-stratum null is a separate job
# (run_imgt_null.sbatch). Light/medium per task: full-node CPUs, modest memory.
#SBATCH --job-name=pbcr_claim
#SBATCH --partition=p.hpcl94c
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/claim_%A_%a.out
#SBATCH --error=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs/claim_%A_%a.err
set -euo pipefail

REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/personal_proteome_panel
OUT=/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
HDFBASE=/fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA
VARIANTS=(peptdeep_1pp peptdeep_2pp peptdeep_retrained_1pp peptdeep_retrained_2pp)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
HDFDIR=$HDFBASE/alphanovo_multislope_fragann_comp02_$V

cd "$REPO"
export PLASMA_BCR_SOURCE=/fs/pool/pool-mann-projects/Johannes/Plasma_BCR
export PLASMA_BCR_POOL_DIR=$OUT/pools_fulldepth
export PLASMA_BCR_IGBLAST_DIR=$OUT/igblast_fulldepth
export PLASMA_BCR_RESULTS_DIR=$OUT/results_fulldepth_$V
export PATH="$REPO/experiments/plasma_bcr/.pixi/envs/default/bin:$PATH"
echo "variant=$V host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date -Is)"

# E3 — MS fragment-ion evidence (per-run SpecLib .hdf)
uv run python experiments/plasma_bcr/17_fragment_evidence.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --hdf-dir "$HDFDIR"

# E4 — clonal-lineage check
uv run python experiments/plasma_bcr/18_clonal_lineage.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR"

# E5 — confirmatory human full-length 100% non-Ig contaminant screen
uv run python experiments/plasma_bcr/06b_human_screen.py \
  --results-dir "$PLASMA_BCR_RESULTS_DIR" --threads "$SLURM_CPUS_PER_TASK"

echo "done variant=$V $(date -Is)"
