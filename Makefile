PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

# Cap the process pool.
PARALLEL := -n auto --maxprocesses 8 --dist loadfile

CLUSTER_SCRIPT := tests/test.sh

# SLURM presets
SBATCH_hyde  := --partition=p.hpcl93 --gres=gpu:2
SBATCH_dais  := --partition=gpu1 --gres=gpu:h200:2
SBATCH_raven := --partition=gpu --gres=gpu:a100:4 --cpus-per-task=8 --mem=256G

SITE ?=
SBATCH_ARGS ?= $(SBATCH_$(SITE))

# Without this, a misspelled site expands to nothing and the job still submits.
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
