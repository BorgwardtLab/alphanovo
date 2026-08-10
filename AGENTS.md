# Agents Markdown specification

This file is intended for AI coding agents working in this repository.

If the user makes a comment that may affect agent behavior across future conversations, update this `AGENTS.md` file so the instruction persists.

Always take time to ask precise, thought-through questions before implementing ambiguous or high-impact changes. Clarify design choices and make sure the user has a clear picture of the change being made. Do this without being naggy: use concrete trade-offs and targeted questions to surface important decisions.

Focus on technical implementation, not on owning product decisions. Surface relevant trade-offs and constraints clearly, but leave final calls to the user.

## Thinking instructions

Spend reasoning effort on pragmatic, logical analysis: constraints, trade-offs, failure modes, implementation details, and concrete next steps. Do not spend thinking tokens on emotional self-talk, self-reassurance, or performative empathy.

Use literal, domain-specific language in plans, status updates, documentation, and explanations. Avoid metaphorical labels such as "sidecar," "arm," or "lane" and unexplained architecture jargon when concrete nouns work. Name the exact process, job, file, checkpoint, input, output, or dependency and state what it does; define any necessary technical term once.

## Project overview

This repository contains `alphanovo`, a deep learning project for de novo peptide sequencing.

Main paths:

- `alphanovo/dataset/`: dataset loading, transforms, collate logic, preprocessing, peak features, and context lookups.
- `alphanovo/model/`: model components, Lightning modules, training/evaluation logic, distributed helpers, and decoding.
- `alphanovo/tokenizers/`: peptide tokenizers and sequence converters.
- `alphanovo/utils/`: metrics, callbacks, spectrum processing, FASTA helpers, plotting, IO, and shared utilities.
- `alphanovo/runtime/`: runtime controllers and mixins.
- `kaleidoscope/`: production proteogenomic mapping, spectrum-level target/decoy calibration, cohort
  FDR, and cohort attribution. Its public CLI commands are `kaleidoscope run`,
  `kaleidoscope cohort-fdr`, and `kaleidoscope cohort-attribution`; keep their input contracts and
  launch workflow documented in `experiments/kaleidoscope/README.md`.
- `config/`: Hydra defaults for model, data, preprocessing, training, inference, logging, compute, loaders, and Submitit launchers.
- `experiments/`: Hydra experiment overrides and experiment-specific scripts.
- `scripts/`: training, inference, and preprocessing entry points.
- `external_model_evals/`: external model evaluation helpers and CLIs.
- `tests/`: pytest test suite and small committed fixtures under `tests/test_data/`.
- `nbs/`, `figures/`, `docs/`: notebooks, figure scripts, and project documentation.

When changing repository organization, public workflows, training/inference entry points, or major data/model flow, update the relevant documentation in the same change so docs do not drift.

Brainstorm, plan, review, and similar working documents under `docs/` are local planning artifacts unless the user explicitly asks to version them.

## Environment and project management

Use `uv` for dependency management.

Common commands:

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format .
uv run ty check
```

Avoid adding ad hoc virtualenv, conda, or pip workflows unless explicitly requested. Keep `pyproject.toml` and `uv.lock` in sync when changing dependencies.

Run Hydra commands from the project root. The `experiments/` directory is added to Hydra's config search path via the `searchpath` directive in each entry-point root (`config/train.yaml`, `config/inference.yaml`), so the relative path `file://experiments` must resolve from the repository root.

## SLURM jobs

- Never cancel or modify jobs you did not submit.
- Only cancel jobs that you explicitly started in the current session.
- Always use `sbatch` to submit jobs. Never SSH to partition names.
- Submit jobs in parallel unless explicitly told to run them sequentially.
- Be conservative with resources (workers, memory) while avoiding OOM; estimate usage before submitting jobs, and start small when uncertain.
- Prefer Hydra experiment entry points under `experiments/` with launchers from `config/hydra/launcher/` for cluster training/evaluation workflows.
- Keep generated logs, checkpoints, and run outputs out of git unless the user explicitly asks to version a small artifact.

## Git commits and pull requests

- No co-authorship: do not add yourself as a co-author on commits or PR descriptions.
- Use conventional commit syntax: `feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`, etc., followed by a lowercase description.
  - Example: `fix: use product for peptide confidence score`.
- Stage only files that belong to the requested change. Do not include unrelated local modifications.
- PR descriptions should be minimal: include only a summary of the changes and the motivation for the PR.
- During rebases/merges, do not regenerate or modify `uv.lock` unless explicitly asked. Restore the original version or leave it unchanged.
- Do not include image shields, badges, or similar visual markers advertising specific skills, workflows, agents, or tools used to produce the PR.

## Worktrees

All git worktrees should be created in the `worktrees/` directory and based on `main` unless explicitly specified otherwise:

```bash
git worktree add worktrees/<branch-name> -b <branch-name> main
```

## Code style

- All imports belong at the top of the module. Do not put `import`/`from ... import` statements inside functions, methods, or other nested scopes.
- Do not hide imports behind `if TYPE_CHECKING:` or similar type-only conditionals; import those dependencies normally at module import time.
- Do not add `from __future__ import annotations`. The project targets Python 3.12+, where PEP 604 unions and builtin generics already work at runtime, so the import is unnecessary noise.
- Be sparing. Write few comments and make each one earn its line; a wall of commentary buries the one remark that mattered.
- Do not add comments that simply restate the code. Use comments only to explain non-obvious reasoning, constraints, or domain assumptions.
- Always motivate, always say why. Code alone is not documentation: explain why the code is the way it is and show your workings — the constraint that forced it, the measurement behind a threshold, the alternative rejected.
- Comments are sentences, with a capital letter and a full stop, or a colon when they introduce what follows. They are well-written prose describing the code, not scribblings in the margin. A comment trailing a line of code may be a phrase, without punctuation.
- Do not use section-separator comments such as `# ------- section -------`.
- Prefer clear, explicit code over clever abstractions.
- Do not preserve backwards compatibility unless the user explicitly asks for it. Prefer clean renames, direct migrations, and removing old paths or shims over compatibility layers.
- Do not introduce silent fallbacks for required configuration. Access required config values directly so misconfiguration fails loudly.
- Avoid defensive defaults that hide data, model, or training problems.
- Avoid using `getattr` to access required attributes. Fail loudly when required state is missing.
- Use Typer for new package CLIs and experiment entry points. Do not add new argparse-based CLIs; migrate existing CLI surfaces to Typer when refactoring them.
- Do not add agent-facing bookkeeping to the codebase. Hand-bumped schema or "contract" version counters, meaning-changed markers, and similar devices exist to reassure whoever last edited the file; nothing reads them, so they silently go stale and are worse than absent. If a staleness or identity signal is genuinely required, derive it from content, such as a digest of the thing it describes, so it cannot drift. Reasoning about whether a change alters a published meaning belongs in the commit message and the review, not in a constant.

## Docstrings

Use NumPy-style docstrings for public functions, classes, and methods.

Keep them terse and in plain English. Aim at someone who knows the domain but not this codebase:
domain words like FDR, decoy, spectrum, ORF, or PSM are fine, but reach for the ordinary word over
the technical one whenever it says the same thing, and drop ceremony such as "note that" or "this
function is responsible for". A docstring that says why in two sentences beats one that says it in
six. Terse does not mean silent: the constraint, the measurement, and the rejected alternative all
stay, they are just stated briefly.

If a docstring includes examples, make them complete and runnable. Include all required imports and expected output.

Example:

```python
def my_function(x: torch.Tensor) -> torch.Tensor:
    """Process input tensor.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (B, N).

    Returns
    -------
    torch.Tensor
        Processed tensor of shape (B, N).

    Example
    -------
    >>> import torch
    >>> from alphanovo.module import my_function
    >>> x = torch.randn(4, 10)
    >>> result = my_function(x)
    >>> result.shape
    torch.Size([4, 10])
    """
    return x * 2
```

Docstring examples are automatically tested when running `pytest`. The test suite uses both `xdoctest` and Python's built-in `doctest` to verify examples.

## Testing

Use the pytest-based test suite. Prefer focused pytest runs while iterating, then run broader checks before finishing changes that affect imports, CLIs, data contracts, or training behavior.

```bash
uv run pytest <tests-or-files>
uv run pytest
```

Testing guidelines:

- Make extensive use of fixtures instead of setup/teardown blocks or repeated local setup.
- Every test should assert meaningful production behavior.
- Remove dead test code when you encounter it:
  - unused fixtures
  - duplicate fixtures shadowing equivalent broader fixtures in `conftest.py`
  - unused imports
  - cosmetic tests with no assertions
  - permanently skipped tests with no realistic path to running
  - dead fixture data that tests never access
- Keep tests deterministic and avoid relying on local large datasets unless explicitly marked/skipped.

### Real-hardware distributed testing

When adding or debugging distributed logic such as DDP, NCCL collectives, or `sync_dist=True` logging, prefer tests that run on real GPUs and skip automatically when the required hardware/backends are not available.

- How to run on the cluster: submit `tests/test.sh`; it requests 2 GPUs and runs `pytest`.
- How tests should behave on non-GPU machines/CI: use `pytest.mark.skipif(...)` to skip when:
  - `torch.cuda.is_available()` is false, or `torch.cuda.device_count() < 2`
  - `torch.distributed` is unavailable, or `torch.distributed.is_nccl_available()` is false
- `tests/test.sh` exports `DDP_TIMEOUT_SECONDS=300` to fail fast on distributed deadlocks/timeouts during hardware runs.

## Metrics and multi-GPU support

All metrics inherit from `torchmetrics.Metric` and must work correctly in distributed training environments.

- Use `self.add_state(name, default=..., dist_reduce_fx="sum"|"cat")` for all state variables.
- Keep tensors on their original device during metric updates. Do not move tensors to CPU before updating metrics, because that breaks distributed synchronization.
- Use `sync_dist=True` in PyTorch Lightning logging when metrics must synchronize across processes.
- Add corresponding multi-GPU consistency tests for new metrics.
- Document distributed training behavior in the metric docstring.

## Data and artifacts

- Do not modify any file outside this repository unless explicitly instructed to do so and, in those cases, ask for confirmation before writing. External paths may be read for reference when explicitly requested.
- Treat raw data, materialized datasets, model checkpoints, TensorBoard logs, W&B outputs, Comet outputs, and run outputs as local artifacts by default.
- Do not commit files from `data/`, `.venv/`, `.ruff_cache/`, `logs/`, `runs/`, `output/`, `outputs/`, `multirun/`, `wandb/`, or `results/` unless explicitly requested and appropriate.
- When adding scripts that produce artifacts, make output paths configurable and default to ignored directories.
- Test fixtures derived from real data must remain tiny, portable files committed under `tests/test_data/`; aggressively subsample them so tests run quickly and never depend on large local or cluster-only paths.

## Logging

Use `loguru` for logging. Logs should go to standard output and to a file when adding or changing logging setup.
