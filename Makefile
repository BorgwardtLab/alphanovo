# Two lanes. A quick CPU-only run for the local loop, and the GPU and distributed suite on
# a SLURM cluster. AGENTS.md documents the rest as plain commands (`uv sync --extra dev`,
# `uv run ruff check .`, `uv run ty check`) instead of wrapping them here. Focused runs need
# no target at all. `addopts` carries no xdist, so `uv run pytest <file>` already runs in one
# process and starts fast.

PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

# Cap the pool. This suite spends most of its time importing, so each extra worker re-imports
# the whole model stack to do a smaller share of the work. `loadfile` keeps a module on one
# worker, so its session-scoped fixtures build once rather than once per worker.
PARALLEL := -n auto --maxprocesses 8 --dist loadfile

CLUSTER_SCRIPT := tests/test.sh

# Scheduling is the only thing that differs between clusters, so it lives here and the
# script's `#SBATCH` lines name no partition, account or QoS. Partitions and gres spellings
# come from config/hydra/launcher, which already records each cluster's shape. See its README.
#
# raven is the awkward one. Its shared `gpu1` partition grants a single GPU, and the
# distributed tests need two, so the only documented way there is the exclusive `gpu`
# partition, which bills a whole node. Use `SITE=raven` when you want NCCL coverage. For
# anything else, `SBATCH_ARGS="--partition=gpu1 --gres=gpu:a100:1"` costs one shared GPU and
# skips the two-GPU tests.
SBATCH_hyde  := --partition=p.hpcl93 --gres=gpu:2
SBATCH_dais  := --partition=gpu1 --gres=gpu:h200:2
SBATCH_raven := --partition=gpu --gres=gpu:a100:4 --cpus-per-task=8 --mem=256G

SITE ?=
SBATCH_ARGS ?= $(SBATCH_$(SITE))

# Without this, a misspelled site expands to nothing and the job still submits. It then lands
# on whatever partition the cluster falls back to, which on hyde is p.hpcl8 and its RTX 5000s.
ifneq ($(SITE),)
ifeq ($(SBATCH_$(SITE)),)
$(error unknown SITE '$(SITE)'; known sites: hyde dais raven)
endif
endif

.DEFAULT_GOAL := help
.PHONY: help test test-cluster

help: ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  make test-cluster SITE=hyde|dais|raven      per-site partition and gres"
	@echo "  make test-cluster SBATCH_ARGS=\"...\"          raw sbatch flags instead"

test: ## Quick run on CPU only; GPU and distributed tests skip themselves
	CUDA_VISIBLE_DEVICES= $(PYTEST) $(PARALLEL) $(TEST_PATHS)

# A workstation and CI both lack `sbatch`. Say so and name the local lane rather than running
# something other than what was asked for.
test-cluster: ## Submit the GPU and distributed suite to SLURM and print the job id
	@command -v sbatch >/dev/null 2>&1 || { \
		echo "sbatch not found: this target needs a SLURM login node."; \
		echo "Run 'make test' for the CPU-only lane instead."; \
		exit 1; }
	@mkdir -p logs/slurm_logs
	sbatch $(SBATCH_ARGS) $(CLUSTER_SCRIPT)
