PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

PARALLEL := -n auto --maxprocesses 8 --dist loadfile

# SLURM presets. Each gres names the card: hpcl91 also exposes MIG slices, so a
# bare `gpu:N` can allocate partial cards. Multi-GPU goes to hpcl94g, which has
# the faster host-to-device link and is not shared with a co-tenant lab.
SBATCH_hyde  := --partition=p.hpcl94g --gres=gpu:h100:2 --cpus-per-task=16 --mem=48G
SBATCH_dais  := --partition=gpu1 --gres=gpu:h200:2 --cpus-per-task=16 --mem=48G
SBATCH_raven := --partition=gpu --gres=gpu:a100:4 --cpus-per-task=8 --mem=256G
SBATCH_viper := --partition=apu --constraint=apu --gres=gpu:2 --cpus-per-task=48 --mem=200G

SITE ?=
SBATCH_ARGS ?= $(SBATCH_$(SITE))

# Without this, a misspelled site expands to nothing and the job still submits.
ifneq ($(SITE),)
ifeq ($(SBATCH_$(SITE)),)
$(error unknown SITE '$(SITE)'; known sites: hyde dais raven viper)
endif
endif

.DEFAULT_GOAL := help
.PHONY: help test test-cluster

help: ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  make test-cluster SITE=hyde|dais|raven|viper  per-site partition and gres"
	@echo "  make test-cluster SBATCH_ARGS=\"...\"          raw sbatch flags instead"

test: ## Quick run on CPU only; GPU and distributed tests skip themselves
	CUDA_VISIBLE_DEVICES= $(PYTEST) $(PARALLEL) $(TEST_PATHS)

# Fail with a pointer to the local lane rather than running something else.
test-cluster: ## Submit the GPU and distributed suite to SLURM and print the job id
	@command -v sbatch >/dev/null 2>&1 || { \
		echo "sbatch not found: this target needs a SLURM login node."; \
		echo "Run 'make test' for the CPU-only lane instead."; \
		exit 1; }
	@mkdir -p logs/slurm_logs
	sbatch $(SBATCH_ARGS) --job-name=tests --nodes=1 --ntasks-per-node=1 \
		--time=01:00:00 --output=logs/slurm_logs/%j_tests.out \
		--wrap="uv run --no-sync python -m tests.run_cluster"
