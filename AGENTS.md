# Agents Markdown specification

This file is intended for AI coding agents working in this repository.

If the user makes a comment that may affect agent behavior across future conversations, update this `AGENTS.md` file so the instruction persists.

Always take time to ask precise, thought-through questions before implementing ambiguous or high-impact changes. Clarify design choices and make sure the user has a clear picture of the change being made. Do this without being naggy: use concrete trade-offs and targeted questions to surface important decisions.

Focus on technical implementation, not on owning product decisions. Surface relevant trade-offs and constraints clearly, but leave final calls to the user.

## Thinking instructions

Spend reasoning effort on pragmatic, logical analysis: constraints, trade-offs, failure modes, implementation details, and concrete next steps. Do not spend thinking tokens on emotional self-talk, self-reassurance, or performative empathy.

## Project overview

This repository contains `alphanovo`, a deep learning project for de novo peptide sequencing.

Main paths:

- `alphanovo/dataset/`: dataset loading, transforms, collate logic, preprocessing, peak features, and context lookups.
- `alphanovo/model/`: model components, Lightning modules, training/evaluation logic, distributed helpers, and decoding.
- `alphanovo/tokenizers/`: peptide tokenizers and sequence converters.
- `alphanovo/utils/`: metrics, callbacks, spectrum processing, FASTA helpers, plotting, IO, and shared utilities.
- `alphanovo/runtime/`: runtime controllers and mixins.
- `config/`: Hydra defaults for model, data, preprocessing, training, inference, logging, compute, loaders, and Submitit launchers.
- `experiments/`: Hydra experiment overrides and experiment-specific scripts.
- `scripts/`: training, inference, and preprocessing entry points.
- `external_model_evals/`: external model evaluation helpers and CLIs.
- `tests/`: pytest test suite and small committed fixtures under `tests/test_data/`.
- `nbs/`, `docs/`: notebooks and project documentation.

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
- For metaproteomics CPU mapping, use one multi-CPU allocation with a bounded process pool
  over one single-CPU job per partition. Bind workers to allocated logical CPUs, verify SMT
  sibling use, and budget memory per worker; two SMT threads do not imply twice the throughput.
  Do not leave allocated logical CPUs unused without a measured throughput or memory reason.
  Avoid loading the same large read-only index independently in every worker when it can be shared safely.
- For metaproteomics mapping, prioritize time to results and efficient high core counts on
  `p.hpcl94c` over minimizing RAM. Provision ample memory for throughput; do not choose
  smaller chunks or low worker counts merely to save memory. Keep resource probes brief
  and use measured physical-core/SMT throughput to choose production settings.
- When a metaproteomics search cohort changes, retain all identifications from the requested search.
  Reuse completed mapping coverage when the native constraints, mass windows, references, and engine
  provenance establish exact equivalence; scan only uncovered constraints or mass-window regions.
  Peptide identity alone is not sufficient evidence for reusing a spectrum-constrained mapping.
- For long-running metaproteomics mapping, log meaningful stage changes and aggregate progress
  approximately once per minute. Keep progress lightweight: avoid per-query logging, directory
  rescans, or repeatedly rewriting growing completion manifests just to emit a heartbeat.
- Estimate resources before submission and avoid OOM. For workloads other than the
  throughput-prioritized metaproteomics mapping above, start small when uncertain.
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
- Do not add comments that simply restate the code. Use comments only to explain non-obvious reasoning, constraints, or domain assumptions.
- Do not use section-separator comments such as `# ------- section -------`.
- Do not put hard measurements in comments or docstrings. Timings, module counts, row counts, and test counts go stale silently and then mislead. State the mechanism and the direction of the trade-off instead, and keep the measured numbers in the commit message or PR description, where they are timestamped.
- Prefer clear, explicit code over clever abstractions.
- Experiments and analyses must reuse existing package and CLI behavior, especially `alphanovo/cli/extend_fasta.py`, instead of moving analysis-specific policy into package modules. If the existing API cannot support an analysis without a package behavior change, discuss that change with the user first; otherwise keep eligibility preprocessing under `experiments/`.
- Keep metaproteomics analysis changes narrow and minimize custom code. Use native tools such as DuckDB to replace custom processing, not to add another framework, database abstraction, worker pool, or permanent benchmarking system. Reuse the existing scientific attribution code.
- Do not call the two decode directions "arms" (no `_arm` suffixes, no "decoder arm" prose). Use "decoder" or "direction"; "arm" is reserved for bandits and limbs.
- Do not preserve backwards compatibility unless the user explicitly asks for it. Prefer clean renames, direct migrations, and removing old paths or shims over compatibility layers.
- Do not introduce silent fallbacks for required configuration. Access required config values directly so misconfiguration fails loudly.
- Avoid defensive defaults that hide data, model, or training problems.
- Avoid using `getattr` to access required attributes. Fail loudly when required state is missing.
- Use Typer for new package CLIs and experiment entry points. Do not add new argparse-based CLIs; migrate existing CLI surfaces to Typer when refactoring them.

## Docstrings

Use NumPy-style docstrings for public functions, classes, and methods.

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

Docstring examples are automatically tested when running `pytest` via `xdoctest` (which replaces the built-in `doctest` plugin).

## Testing

Use the pytest-based test suite. Prefer focused pytest runs while iterating, then run broader checks before finishing changes that affect imports, CLIs, data contracts, or training behavior.

```bash
uv run pytest <tests-or-files>   # focused; single-process, so it starts fast
make test                        # quick CPU-only lane over the whole suite
make test-cluster                # GPU and distributed lanes on SLURM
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

- How to run on the cluster: `make test-cluster SITE=hyde|dais|raven`, which supplies that site's partition and gres (presets derived from `config/hydra/launcher/`). `tests/test.sh` itself names no partition, account or QoS; `SBATCH_ARGS="..."` passes raw flags for a site with no preset, and an unrecognised `SITE` fails rather than quietly submitting to the default partition.
- The GPU request is a default, not a requirement: the tests gate on device count, so a smaller allocation runs a narrower subset. On `raven`, the two GPUs the NCCL tests need require the exclusive `gpu` partition (a whole billed node); use `SBATCH_ARGS="--partition=gpu1 --gres=gpu:a100:1"` for a cheaper single-GPU run.
- How tests should behave on non-GPU machines/CI: use `pytest.mark.skipif(...)` to skip when:
  - `torch.cuda.is_available()` is false, or `torch.cuda.device_count() < 2`
  - `torch.distributed` is unavailable, or `torch.distributed.is_nccl_available()` is false
- `tests/test.sh` exports `DDP_TIMEOUT_SECONDS` so hardware runs fail fast on distributed deadlocks instead of hanging until the SLURM wall clock; the distributed tests read it to set the process-group timeout.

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

## Figures

The sizes and bands below come from the target journal's artwork requirements:
https://www.nature.com/nature/for-authors/final-submission
- **Large-artifact provenance validation belongs on compute nodes.** Submit it with `sbatch`; never hash
  experiment-scale FASTAs, mzMLs, PSM tables, or nested completion manifests on a login node. If figure
  generation performs that validation in-process, submit the complete figure command to a compute node.

- **The artwork bands are hard limits.** All text 5–7 pt, strokes 0.25–1 pt, width ≤183 mm, height ≤170 mm,
  300 dpi. Take every size from `plot_settings` (`font_sizes`, `axes`, `legend`, `linewidths`) rather than
  writing a number into a `fontsize=` argument; a magic `8.5` in one script is how a figure family drifts
  out of the band one panel at a time.
- **Compact by default: no dead margin, no padded-up widths.** Author each panel at the *smallest*
  `plot_settings.preset_sizes` width that still holds its content at 5–7 pt, so a sparse tile is never
  rounded up to a column. Add a finer ratio to the fractional ladder if a panel needs one; never add one
  below `0.125` — see the docstring in `alphanovo/utils/figures/defaults.py` for why that is the
  measured floor.
  - Target: the ink bounding box fills **≥92% of both axes**.
  - `bbox_inches="tight"` does **not** guarantee that. It trims to the artists' extents, so padding that
    lives *inside* an artist is invisible to it — matplotlib's default `legend(borderpad=0.4)` costs a
    legend-only panel roughly 28% of its height.
  - Verify by measurement, not by eye: threshold the emitted PNG and compare the ink bounding box with
    the canvas.
- **Reserved space is measured, not guessed, and the gap holds exactly what is in it.** The width rule
  above governs the panel; this one governs everything around it. A band or gap set to a round number is
  a number that will be wrong the first time the content changes, and on a grid whose cells are pinned
  nothing absorbs the error — it leaves the page.
  - Size each band from the artist it holds, at draw time: measure the rendered title and grow the top
    band to fit it. A 24 pt band under a three-line column title runs the title 3 pt off the top.
  - A row gap holds the next row's title, so it cannot be smaller than one; a column gap between cells
    that share their y axis holds nothing and only has to read as a gap. Do not spend the same number on
    both. Grids whose inner rows are untitled say so and close to the floor.
  - Wrap an axis label only when the axis is short of room in that direction. A label wrapped onto two
    lines to save height costs width once the bars turn vertical and it becomes the y label.
  - Size the page and place the content from **one** call. Sizing a five-row stack for a 74 pt cell and
    then pinning an 80 pt one puts 30 pt through the bottom of the page, and both numbers look right in
    isolation.
- Any background histogram (the pale count bars behind a metric panel, `shared/panel_style.count_backdrop`) must
  label every bar with its sample size. There is no opt-out: an unlabelled bar forces the reader to guess
  whether a swing sits on 300 spectra or 300,000. Panels that share a bin population repeat the labels rather
  than dropping them.
- State the denominator wherever a rate is plotted, in the axis label, the panel title, or a bar label.
- Name biological counting units explicitly: **spectra** or **distinct peptides**, never "rows".
  Verify spectrum identity or peptide deduplication before choosing the label; repeated observations
  of one peptide are not distinct peptides.
- **Iterate in place on canonical figure artifacts.** Regenerate the documented filenames in
  the existing output root. Do not create alternate figure stems, debug image names, or
  scratch figure directories unless the user explicitly requests them. Remove temporary
  visual probes before yielding.
- For Figure 5 artwork requests, deliver a regenerated `fig5.pdf`, not only a code
  change or synthetic render. When publication to the shared figure directory is
  requested, confirm the external write, then publish the coherent figure family
  and its provenance together; verify the shared PDF against the regenerated one.
- **Standalone panels are never lettered; composites stamp letters in code.** A panel script
  emits no `a`/`b`/`c` label because its order can change. The composite owns final reading
  order and must stamp its complete letter sequence reproducibly.
- **Legends belong in their own panel file.** Render the legend as a separate standalone artifact rather
  than placing it inside a data panel, so it can be moved, resized and re-ordered independently. One shared
  legend per figure family, not one per panel.
- **Legends are keys, not captions.** Keep colour/shape labels and brief symbol definitions only.
  Put methods, interpretation, caveats and explanatory prose in the figure caption or documentation,
  not inside standalone or embedded legends.
- **Keep each legend's columns together under its own title.** Do not interleave different
  encodings in a shared grid. Prefer native legend layout over manual per-label placement.
- **Bottom-align neighbouring footer panels and legend blocks by their rendered text.**
  Axes bottoms and vertical centres are not content baselines. Use the minimum publication
  text size consistently within a dense footer; retain the figure-wide panel-letter styling.
- **One style for a figure family.** Call `shared/panel_style.apply_panel_style()` (Arimo, the
  Arial-metric sans) and take model colours, markers and display names from `panel_style`
  (`model_color`, `model_marker`, `MODEL_DISPLAY`, `MODEL_ORDER`). Never hard-code a per-script colour
  list and never patch font rcParams locally after applying a style — a model keeps one colour and one
  glyph across every panel it appears in. Arimo must be installed system-wide (not
  vendored); `alphanovo/utils/figures/fonts.py` asserts it resolves and raises rather
  than falling back.
- **Keep vector text editable.** `pdf.fonttype: 42`, `ps.fonttype: 42` and `svg.fonttype: "none"` so
  labels stay selectable text in Illustrator. Do not flatten text to paths (`svg.fonttype: "path"`)
  unless a specific figure needs font-independent embedding, and say why in a comment when it does.
- **Panels save at their figsize.** `savefig.bbox` stays unset: `"tight"` sizes output to the ink, so
  tiles authored at one width emit at several and no longer align when placed. `save_tile` raises when
  content overflows the canvas instead of silently clipping it.

## Logging

Use `loguru` for logging. Logs should go to standard output and to a file when adding or changing logging setup.
