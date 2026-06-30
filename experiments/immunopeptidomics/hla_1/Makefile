# Regenerate the HLA figures (experiments/immunopeptidomics/hla_1).
#
#   make ifngamma-grid                 # from this directory
#   make -C experiments/immunopeptidomics/hla_1 ifngamma-grid   # from the repo root
#
# Every script writes into <FIGURE_DATA_DIR>/figures/{panels,motif_logos,binder_curves}/.
# Fast targets re-render from cached tables (seconds); `jaccard` and `binder-curve` rebuild
# upstream data and are slow.

export MPLBACKEND := Agg
PY := uv run python

.DEFAULT_GOAL := help
.PHONY: help figures ifngamma-grid logo-binder-counts jaccard motif-logos binder-curve cv

help:  ## List the available targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | sort

figures: jaccard ifngamma-grid logo-binder-counts motif-logos binder-curve cv  ## Rebuild every HLA figure

ifngamma-grid:  ## IFN-gamma 2x2 shared-axis grid -> figures/panels/ifngamma_grid (fast)
	$(PY) plot_ifngamma_grid.py

logo-binder-counts:  ## per-allele reference logos + binder-count tables -> figures/panels/logo_binder_counts (fast)
	$(PY) plot_logo_binder_counts.py

jaccard:  ## Jaccard panel + rebuild ifngamma_hydrophobic.tsv -> figures/panels/panel_jaccard (slow)
	$(PY) plot_reference_binder_counts.py

motif-logos:  ## motif-logo grids (10ms, 3ms) -> figures/motif_logos
	$(PY) plot_motif_logos.py --gradient all

binder-curve:  ## binder-recovery curve grid (controls) -> figures/binder_curves (slow; rescores)
	$(PY) run_binder_curve.py --sample-subset controls --reuse-binding-predictions

cv:  ## precursor CV% split violins (AN vs canonical) -> figures/panels/cv_precursors (cached; auto-recomputes if report.parquet mtime changed, --rebuild forces)
	$(PY) plot_cv.py
