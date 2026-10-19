PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

PARALLEL := -n auto --maxprocesses 8 --dist loadfile

LAUNCHER_hyde  := slurm_mpib_h100_tests
LAUNCHER_dais  := slurm_dais_h200_tests
LAUNCHER_raven := slurm_raven_a100_tests

SITE ?=
LAUNCHER ?= $(LAUNCHER_$(SITE))
SUBMIT_ARGS ?=

# Without this, a misspelled site expands to nothing and the job still submits.
ifneq ($(SITE),)
ifeq ($(LAUNCHER_$(SITE)),)
$(error unknown SITE '$(SITE)'; known sites: hyde dais raven)
endif
endif

.DEFAULT_GOAL := help
.PHONY: help test test-cluster

help: ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  make test-cluster SITE=hyde|dais|raven      shared hardware launcher"
	@echo "  make test-cluster LAUNCHER=... SUBMIT_ARGS=\"--dry-run\""

test: ## Quick run on CPU only; GPU and distributed tests skip themselves
	CUDA_VISIBLE_DEVICES= $(PYTEST) $(PARALLEL) $(TEST_PATHS)

test-cluster: ## Submit the GPU and distributed suite to SLURM and print the job id
	uv run python -m alphanovo.cli.submit tests $(if $(LAUNCHER),--launcher $(LAUNCHER)) $(SUBMIT_ARGS)
