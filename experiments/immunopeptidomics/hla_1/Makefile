# Render the retained PXD006939 HLA-I standalone panels.
# Use VARIANT=--deleaked for the strict construction-time holdout.

export MPLBACKEND := Agg
PY := uv run python
REPO_ROOT := $(abspath ../../..)
VARIANT :=

.DEFAULT_GOAL := help
.PHONY: help figures length-recall motif-mirror

help:  ## List the available targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | sort

figures: length-recall motif-mirror  ## Render the current HLA-I standalone panels

length-recall:  ## PTM-aware length metrics, reference-backbone recovery, and top-locus motifs
	cd $(REPO_ROOT) && $(PY) -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall $(VARIANT)

motif-mirror:  ## Search/de novo paired motif comparison
	cd $(REPO_ROOT) && $(PY) -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror $(VARIANT)
