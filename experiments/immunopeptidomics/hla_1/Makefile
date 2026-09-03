# Regenerate the HLA figures (experiments/immunopeptidomics/hla_1).
#
#   make ifngamma-grid                 # from this directory
#   make -C experiments/immunopeptidomics/hla_1 ifngamma-grid   # from the repo root
#
# Every script writes into <FIGURE_DATA_DIR>/figures/hla_1/a375/ (motif grids under motif_logos/).
# Fast targets re-render from cached tables (seconds); `jaccard` and `binder-curve` rebuild
# upstream data and are slow.

export MPLBACKEND := Agg
PY := uv run python
REPO_ROOT := $(abspath ../../..)

.DEFAULT_GOAL := help
.PHONY: help figures ifngamma-grid logo-binder-counts jaccard motif-logos binder-curve cv

help:  ## List the available targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | sort

figures: jaccard ifngamma-grid logo-binder-counts motif-logos binder-curve cv  ## Rebuild every HLA figure

ifngamma-grid:  ## IFN-gamma 2x2 shared-axis grid -> figures/hla_1/a375/ifngamma_grid (fast)
	$(PY) plot_ifngamma_grid.py

logo-binder-counts:  ## per-allele reference logos + binder-count tables -> figures/hla_1/a375/logo_binder_counts (fast)
	$(PY) plot_logo_binder_counts.py

jaccard:  ## Jaccard panel + rebuild ifngamma_hydrophobic.tsv -> figures/hla_1/a375/panel_jaccard (slow)
	$(PY) plot_reference_binder_counts.py

motif-logos:  ## motif-logo grids (10ms, 3ms) -> figures/hla_1/a375/motif_logos
	cd $(REPO_ROOT) && uv run python -m experiments.immunopeptidomics.hla_1.plot_motif_logos --gradient all

binder-curve:  ## binder-recovery curve grid (controls) -> figures/hla_1/a375 (slow; rescores)
	$(PY) run_binder_curve.py --sample-subset controls --reuse-binding-predictions

cv:  ## precursor CV% split violins (AN vs canonical) -> figures/hla_1/a375/cv_precursors (cached; auto-recomputes if report.parquet mtime changed, --rebuild forces)
	$(PY) plot_cv.py
