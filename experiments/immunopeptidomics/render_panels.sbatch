#!/bin/bash
#SBATCH --job-name=hla-panels
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/panels_%j.out

# Render current PXD006939 length, reference-recovery and paired-motif panels.
# Set HLA_CAMPAIGN_CONFIG to the complete-input campaign selected for publication.
set -euo pipefail

JOBS="${RENDER_JOBS:-4}"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT
for variant in "" "--deleaked"; do
  printf '%s\n' "uv run --no-sync python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall $variant" >>"$CMDS"
  printf '%s\n' "uv run --no-sync python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall $variant" >>"$CMDS"
done
xargs -P "$JOBS" -d '\n' -n 1 bash -c 'eval "$0"' <"$CMDS"
