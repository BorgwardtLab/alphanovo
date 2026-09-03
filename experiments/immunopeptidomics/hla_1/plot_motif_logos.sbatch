#!/bin/bash
# Render the AlphaNovo 9-mer binder vs NetMHCpan reference mirror-logo grids (one figure
# per gradient) plus the motif_comparison.tsv. Light CPU job: logo rendering plus a 1000x
# bootstrap and background-null over 6 alleles x 2 gradients.
#SBATCH --job-name=hla_motif_logos
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=12
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/motif_logos_build_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/motif_logos_build_%j.err
set -euo pipefail
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/logo_plot_pipeline
cd "$REPO"
export MPLBACKEND=Agg
echo "start=$(date -Is) host=$(hostname)"

uv run python -m experiments.immunopeptidomics.hla_1.plot_motif_logos \
  --gradient all \
  --jobs "${SLURM_CPUS_PER_TASK:-1}"

echo "done=$(date -Is)"
