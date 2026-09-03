#!/bin/bash
#SBATCH --job-name=panels
#SBATCH --partition=p.hpcl94c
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
#
# The builders are independent of each other, so they run concurrently rather than in sequence. Serially
# this job took 24 minutes while the slowest single builder took 57 seconds -- almost all of it was
# waiting. Concurrency is bounded by RENDER_JOBS (default 8) because each process holds a prediction
# frame in memory. Two builders may legitimately write the same shared legend, which is safe because
# save_tile renames into place.
set -euo pipefail

JOBS="${RENDER_JOBS:-8}"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT
emit() { printf '%s\n' "$*" >>"$CMDS"; }

emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_rank_ridgeline"
emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_core_motifs"
emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_predictor_robustness"
emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_robustness"

# Reference-logo + binder-count panels. These were rendered by hand and so drifted out of step with the
# rest: they still carried the pre-unification Arimo face and the old CasaNovo/Modanovo spellings long
# after every orchestrated panel had moved on. A panel nobody regenerates is a panel nobody notices is
# stale, so they belong in the orchestrator like everything else.
emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_logo_binder_counts"
emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_wells --sample CD165"

for variant in "" "--deleaked"; do
  emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall $variant"
  emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall $variant"
  # The summary rows use the best-powered HLA-A/B/C alleles and the three best-powered DRB1 alleles;
  # these commands render the full per-allele grids. `--alleles ALL` follows the genotypes in the ground
  # truth, so the facet count tracks the data (36 class-I alleles once UWB1289 joined).
  #
  # Width is the 183 mm double-column measure, not the 10.4 in these used to ask for. An atlas authored
  # at 264 mm has to be scaled to 69% at placement, which takes its 6 pt labels to 4.1 pt -- under
  # Nature's 5 pt floor. The builders split a tall atlas into `_stack1`, `_stack2` instead.
  emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL --layout compact --width-in 7.2 --name pxd6939_hla1_motif_mirror_all $variant"
  emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL --width-in 7.2 --name pxd6939_hla2_motif_mirror_all $variant"
  for metric in recall precision; do
    emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall --metric $metric $variant"
    emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall --metric $metric --alleles ALL --layout compact --width-in 7.2 --name pxd6939_hla1_allele_length_${metric}_all $variant"
  done
  emit "uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure $variant"

  # The HLA-II PXD006939 curve/table family. Reads whole prediction directories, which is why this job
  # is sized well above a pure tile render.
  emit "uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves $variant"
  # Removed 2026-08-06, with their builders: the CAPTAn per-allele family (allele coverage curves,
  # logo/binder recovery, allele metric heatmap, terminal bias) and the cross-dataset family
  # (make_model_figure, make_benchmark_figure, make_coverage_curves). PXD006939's AlphaNovo arm is the
  # metaPTCM v0.8.3 checkpoint while CAPTAn and Abelin have no v0.8.3 predictions, so every one of those
  # panels could only put the new checkpoint beside the superseded one in a single chart. The benchmark
  # is PXD006939-only until CAPTAn and Abelin are re-run. Their eval tables and predictions are intact.
done

echo "=== rendering $(wc -l <"$CMDS") builders, $JOBS at a time ==="
# xargs exits 123 if any command failed, after running the rest. That is deliberately different from the
# old `set -e` sequence, where one bad panel abandoned every panel behind it -- which happened twice in
# one afternoon and cost two full renders.
xargs -P "$JOBS" -d '\n' -n 1 bash -c 'echo ">>> START $0"; eval "$0"; rc=$?; echo "<<< DONE($rc) $0"; exit $rc' <"$CMDS"

# Aggregators last: the contact sheet reads the panels the builders just wrote.
# Exact-width layout proofs depend on the five standalone deleaked panels from each class. They remain
# PNG-backed previews; the vector tiles stay separate for Illustrator assembly.
uv run python -m experiments.immunopeptidomics.make_pxd6939_summary_rows --deleaked
uv run python -m experiments.immunopeptidomics.make_robustness_multi
uv run python -m experiments.immunopeptidomics.make_panel_contact_sheet
