# The two lanes worth having: a quick CPU-only run for the local loop, and the GPU and
# distributed suite on a SLURM cluster. Everything else is a plain `uv run` invocation
# (`uv sync --extra dev`, `uv run ruff check .`, `uv run ty check`) and is documented in
# AGENTS.md rather than wrapped here. Focused runs need no target: `addopts` carries no
# xdist, so `uv run pytest <file>` is already single-process and starts fast.

PYTEST := uv run python -m pytest

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

# Cap the pool: this suite is startup-bound, so each extra worker re-imports the whole model
# stack for a shrinking share of the work. `loadfile` keeps a module on one worker so its
# session-scoped fixtures build once instead of once per worker.
PARALLEL := -n auto --maxprocesses 8 --dist loadfile

CLUSTER_SCRIPT := tests/test.sh

# Scheduling is the only thing that genuinely differs between clusters, so it lives here
# rather than being baked into the script, whose `#SBATCH` lines name no partition, account
# or QoS for that reason. Partitions and gres spellings come from config/hydra/launcher,
# which is where this repo already records each cluster's shape; see its README.
#
# raven is the awkward one: its shared `gpu1` partition grants a single GPU, so the only
# documented route to the two that the distributed tests need is the exclusive `gpu`
# partition, which bills a whole node. Prefer `SITE=raven` only when NCCL coverage is the
# point; `SBATCH_ARGS="--partition=gpu1 --gres=gpu:a100:1"` is the cheap, narrower run.
SBATCH_hyde  := --partition=p.hpcl93 --gres=gpu:2
SBATCH_dais  := --partition=gpu1 --gres=gpu:h200:2
SBATCH_raven := --partition=gpu --gres=gpu:a100:4 --cpus-per-task=8 --mem=256G

SITE ?=
SBATCH_ARGS ?= $(SBATCH_$(SITE))

# A misspelled site would otherwise expand to nothing and silently submit with the script
# defaults, landing on whatever partition the site happens to default to.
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

# `sbatch` is absent on a workstation and on CI. Fail loudly and name the local alternative
# rather than silently running something different from what was asked.
test-cluster: ## Submit the GPU and distributed suite to SLURM, wait, then print the log
	@command -v sbatch >/dev/null 2>&1 || { \
		echo "sbatch not found: this target needs a SLURM login node."; \
		echo "Run 'make test' for the CPU-only lane instead."; \
		exit 1; }
	@mkdir -p logs/slurm_logs
	@set -e; \
	job=$$(sbatch --parsable $(SBATCH_ARGS) $(CLUSTER_SCRIPT)); \
	echo "submitted job $$job; waiting (Ctrl-C detaches, the job keeps running)"; \
	while squeue -j "$$job" -h -o %T 2>/dev/null | grep -qE 'PENDING|RUNNING|CONFIGURING|COMPLETING'; do sleep 15; done; \
	state=$$(sacct -j "$$job" --format=State -n 2>/dev/null | head -1 | tr -d ' '); \
	echo "job $$job finished: $$state"; \
	tail -n 40 logs/slurm_logs/$${job}_*.out 2>/dev/null || true; \
	case "$$state" in COMPLETED) exit 0 ;; *) exit 1 ;; esac
