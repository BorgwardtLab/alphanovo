#!/bin/bash
#SBATCH --job-name=panels
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=logs/panels_%j.out

# Render all harmonized panel tiles + the contact sheet. Run from the repo root:
#   sbatch experiments/immunopeptidomics/render_panels.sbatch
set -euo pipefail

uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_rank_ridgeline
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_core_motifs
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
# The single best-powered allele is panel d of the length figures above; these render the per-allele grids.
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL \
  --layout compact --width-in 10.4 --name pxd6939_hla1_motif_mirror_all35
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL \
  --width-in 10.4 --name pxd6939_hla2_motif_mirror_all
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall --metric precision
uv run python -m experiments.immunopeptidomics.make_robustness_multi
uv run python -m experiments.immunopeptidomics.make_panel_contact_sheet
