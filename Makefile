# Entry points for the common development loops.
#
# The bulk lanes opt into xdist explicitly via `PARALLEL` below; `addopts` deliberately does
# not carry it, so focused runs stay single-process. The `ddp`-marked tests cannot run under
# xdist (see tests/integration/test_alphanovo.py) and get their own serial lane.

PYTHON := uv run python
PYTEST := $(PYTHON) -m pytest
SLURM_SCRIPT := tests/test.sh

# Named explicitly because that overrides `testpaths`; `./alphanovo/` runs the doctests.
TEST_PATHS := ./tests/ ./alphanovo/

# Cap the pool: this suite is startup-bound, so each extra worker re-imports the whole model
# stack for a shrinking share of the work. `loadfile` keeps a module on one worker so its
# session-scoped fixtures build once instead of once per worker.
PARALLEL := -n auto --maxprocesses 8 --dist loadfile

.DEFAULT_GOAL := help
.PHONY: help install test test-cpu test-ddp test-all test-cluster test-cluster-wait test-file lint format typecheck check

help: ## List available targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  make test CLUSTER=1   dispatch the full suite to SLURM instead of running locally"
	@echo "  make test-file FILE=tests/unit/test_metrics.py[::test_name]"

install: ## Sync the dev environment
	uv sync --extra dev

test: ## Run the parallel lane on whatever hardware is present (CLUSTER=1 to submit instead)
ifeq ($(CLUSTER),1)
	@$(MAKE) --no-print-directory test-cluster-wait
else
	$(PYTEST) $(PARALLEL) $(TEST_PATHS)
endif

test-cpu: ## Run the parallel lane with GPUs hidden, as CI does
	CUDA_VISIBLE_DEVICES= $(PYTEST) $(PARALLEL) $(TEST_PATHS)

test-ddp: ## Run only the ddp-marked tests, serially (needs 2 GPUs)
	$(PYTEST) -n 0 -m ddp ./tests/

test-all: ## Run both lanes locally: parallel bulk, then ddp serially
	$(PYTEST) $(PARALLEL) $(TEST_PATHS)
	$(PYTEST) -n 0 -m ddp ./tests/

test-file: ## Run one file or selector, serially for readable output
	@test -n "$(FILE)" || { echo "FILE is required, e.g. make test-file FILE=tests/unit/test_metrics.py"; exit 2; }
	$(PYTEST) -n 0 "$(FILE)"

# `sbatch` is absent on a workstation and on CI. Fail loudly and name the local
# alternative rather than silently running something different from what was asked.
test-cluster: ## Submit both lanes to SLURM and return the job id
	@command -v sbatch >/dev/null 2>&1 || { \
		echo "sbatch not found: this target needs a SLURM login node."; \
		echo "Run 'make test-all' to run both lanes locally instead."; \
		exit 1; }
	@mkdir -p logs/slurm_logs
	@sbatch $(SLURM_SCRIPT)

test-cluster-wait: ## Submit both lanes to SLURM, block until done, then print the log
	@command -v sbatch >/dev/null 2>&1 || { \
		echo "sbatch not found: this target needs a SLURM login node."; \
		echo "Run 'make test-all' to run both lanes locally instead."; \
		exit 1; }
	@mkdir -p logs/slurm_logs
	@set -e; \
	job=$$(sbatch --parsable $(SLURM_SCRIPT)); \
	echo "submitted job $$job; waiting (Ctrl-C detaches, the job keeps running)"; \
	while squeue -j "$$job" -h -o %T 2>/dev/null | grep -qE 'PENDING|RUNNING|CONFIGURING|COMPLETING'; do sleep 15; done; \
	state=$$(sacct -j "$$job" --format=State -n 2>/dev/null | head -1 | tr -d ' '); \
	echo "job $$job finished: $$state"; \
	tail -n 40 logs/slurm_logs/$${job}_tests.out 2>/dev/null || true; \
	case "$$state" in COMPLETED) exit 0 ;; *) exit 1 ;; esac

lint: ## Check style
	uv run ruff check .

format: ## Apply formatting
	uv run ruff format .

typecheck: ## Check types
	uv run ty check

check: lint typecheck test ## Lint, typecheck, then run the parallel lane
