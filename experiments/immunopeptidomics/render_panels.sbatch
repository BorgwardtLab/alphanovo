#!/bin/bash
#SBATCH --job-name=panels
#SBATCH --partition=p.hpcl93
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/panels_%j.out

# Render every immunopeptidomics figure -- the harmonized panel tiles, the dataset-level HLA-II families
# and the contact sheet. Run from the repo root:
#   sbatch experiments/immunopeptidomics/render_panels.sbatch
#
# Every ground-truth-dependent panel is rendered twice: once on the full search ground truth and once on
# the train/test-deleaked subset (`--deleaked`, peptides absent from every training-sequence list). The
# deleaked pass needs `shared/eval_matrix.sbatch` to have written <eval_dir>/deleaked/ first. Panels driven
# by de novo peptide sets or binding-predictor scores rather than a ground-truth denominator
# (rank ridgeline, core motifs, predictor robustness) do not move and are rendered once.
set -euo pipefail

uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_rank_ridgeline
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_core_motifs
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness
uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness

for variant in "" "--deleaked"; do
  uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall $variant
  uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall $variant
  # The single best-powered allele is panel d of the length figures above; these render the per-allele
  # grids. `--alleles ALL` follows the genotypes in the ground truth, so the facet count tracks the data
  # (36 class-I alleles once UWB1289 joined) instead of being frozen into a filename.
  uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL \
    --layout compact --width-in 10.4 --name pxd6939_hla1_motif_mirror_all $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL \
    --width-in 10.4 --name pxd6939_hla2_motif_mirror_all $variant
  for metric in recall precision; do
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall \
      --metric "$metric" $variant
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall \
      --metric "$metric" --alleles ALL --layout compact --width-in 10.4 \
      --name "pxd6939_hla1_allele_length_${metric}_all" $variant
  done
  uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure $variant

  # Dataset-level HLA-II families (cross-dataset curves, CAPTAn per-allele). These read whole prediction
  # directories, which is why this job is sized well above a pure tile render.
  uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_model_figure $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_benchmark_figure $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_coverage_curves $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_allele_coverage_curves $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_logo_binder_recovery $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_allele_metric_heatmap $variant
  uv run python -m experiments.immunopeptidomics.hla_2.make_terminal_bias_figure $variant
done

uv run python -m experiments.immunopeptidomics.make_robustness_multi
uv run python -m experiments.immunopeptidomics.make_panel_contact_sheet
