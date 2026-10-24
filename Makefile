PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

PARALLEL := -n auto --maxprocesses 8 --dist loadfile

LAUNCHER_hyde  := slurm_mpib_h100_hpcl94g
LAUNCHER_dais  := slurm_dais_h200_gpu1
LAUNCHER_raven := slurm_raven_a100_gpu
LAUNCHER_viper := slurm_viper_mi300a_apu

RESOURCE_ARGS_dais := --override resources.slurm_additional_parameters.gres=gpu:h200:2
RESOURCE_ARGS_raven := --override resources.gpus_per_node=4 \
	--override resources.slurm_gpus_per_task=4 \
	--override resources.cpus_per_task=8 --override resources.mem_gb=256
RESOURCE_ARGS_viper := --override resources.cpus_per_task=48 --override resources.mem_gb=200 \
	--override resources.gpus_per_node=null --override resources.slurm_gpus_per_task=null

SITE ?=
LAUNCHER ?= $(LAUNCHER_$(SITE))
SUBMIT_ARGS ?=

# Without this, a misspelled site expands to nothing and the job still submits.
ifneq ($(SITE),)
ifeq ($(LAUNCHER_$(SITE)),)
$(error unknown SITE '$(SITE)'; known sites: hyde dais raven viper)
endif
endif

.DEFAULT_GOAL := help
.PHONY: help test test-cluster

help: ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  make test-cluster SITE=hyde|dais|raven|viper      shared hardware launcher"
	@echo "  make test-cluster LAUNCHER=... SUBMIT_ARGS=\"--dry-run\""

test: ## Quick run on CPU only; GPU and distributed tests skip themselves
	CUDA_VISIBLE_DEVICES= $(PYTEST) $(PARALLEL) $(TEST_PATHS)

test-cluster: ## Submit the GPU and distributed suite to SLURM and print the job id
	uv run python -m alphanovo.cli.submit tests $(if $(LAUNCHER),--launcher $(LAUNCHER)) $(RESOURCE_ARGS_$(SITE)) $(SUBMIT_ARGS)
