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
uv run python -m experiments.immunopeptidomics.make_panel_contact_sheet
