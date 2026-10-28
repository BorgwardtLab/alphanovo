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
- `alphanovo/entrapment/`: entrapment panels, shuffled controls, error estimators and accepted-PSM readers.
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
- Prefer job-failure and final-completion events over periodic status polling. Use scheduler dependencies for stage handoffs and notifications.
- Be conservative with resources (workers, memory) while avoiding OOM; estimate usage before submitting jobs, and start small when uncertain.
- Prefer Hydra experiment entry points under `experiments/` with launchers from `config/hydra/launcher/` for cluster training/evaluation workflows.
- Document experiment launch commands in module-level docstrings; READMEs are also suitable. Use existing Hydra/Submitit entry points instead of a custom relaunch wrapper.
- Keep one launcher preset per cluster and partition. Use overrides for GPU types, node counts, tests, and experiment resources instead of adding launcher variants.
- Adapt resource overrides to current availability while respecting site policy and workload requirements. Explain the specific bottleneck to the user when resources block progress.
- Keep generated logs, checkpoints, and run outputs out of git unless the user explicitly asks to version a small artifact.

## Git commits and pull requests

- Run commit hooks normally; a request to commit does not authorize bypassing them.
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

- Keep documentation concise and direct. Remove unnecessary caveats and repeated qualifications. Avoid the words, phrases, and framing listed at https://claudisms.ai/ unless no clear alternative preserves the meaning.
- Use direct scientific descriptions; omit deployment terminology.
- Call prediction scores "scores"; omit the "native" qualifier.
- Write READMEs for humans: explain the purpose, define key terms, and show the main entry point. Leave technical details in the code; omit tables that repeat config filenames and one-off run reports.
- Prefer reusable launcher configurations and a shared debug setup over one-off experiment or data-preparation launchers.
- Keep DIA and DDA workflows parallel: shared inference and FASTA preparation,
  engine-specific search and analysis, and per-stage configurations and launchers.
- Keep experiment configs as overrides of shared defaults; omit settings that already match those defaults.
- Document repository-specific behavior without restating dependency documentation or APIs. Omit warnings about invalid invocations when the resulting error already explains the problem.
- All imports belong at the top of the module. Do not put `import`/`from ... import` statements inside functions, methods, or other nested scopes.
- Do not hide imports behind `if TYPE_CHECKING:` or similar type-only conditionals; import those dependencies normally at module import time.
- Do not add `from __future__ import annotations`. The project targets Python 3.12+, where PEP 604 unions and builtin generics already work at runtime, so the import is unnecessary noise.
- Do not add comments that simply restate the code. Use comments only to explain non-obvious reasoning, constraints, or domain assumptions.
- Do not use section-separator comments such as `# ------- section -------`.
- Do not put hard measurements in comments or docstrings. Timings, module counts, row counts, and test counts go stale silently and then mislead. State the mechanism and the direction of the trade-off instead, and keep the measured numbers in the commit message or PR description, where they are timestamped.
- Prefer clear, explicit code over clever abstractions.
- Follow TigerStyle naming: use concrete nouns and verbs, spell out abbreviations,
  and put units and qualifiers after the quantity they describe.
- Refactor complex scientific functions instead of suppressing Ruff's cyclomatic
  complexity checks. Scientific code has the same readability requirements.
- Minimize inline Ruff suppressions. Keep an exception only when it has a
  specific justification and the alternative would make the code less clear.
- Keep shared constants under `alphanovo/constants/` in modules with single-word
  filenames; import them directly rather than through implementation modules.
- Use `pyprojroot.here()` for repository discovery instead of fixed parent counts.
- Let `uv run` manage Python interpreters and environments; avoid custom interpreter selection and `PYTHONPATH` setup for project entry points.
- Run saved inference configurations through `scripts.inference`; use analysis indexes only to locate evaluation outputs.
- Keep changes small: reuse existing helpers, remove redundant wrappers and validation, and add code only for a concrete requirement. Before implementing a helper, check existing project helpers and external dependency APIs for equivalent functionality.
- For experiment inputs and artifacts, load configured paths directly and record
  those paths in configuration and artifact records. Do not add file-content
  hashes, producer-code fingerprints, inode/timestamp tracking or symlink/hard-link
  alias rejection unless explicitly requested. Keep scientific validation separate
  from file provenance. Use explicit stage dependencies instead of runtime audit
  files, repeated input scans or producer revalidation. Treat configured paths
  and generated artifacts as trusted.
- Do not use assignment expressions (`:=`) in conditions. Assign values to named variables before checking them.
- Use structural pattern matching to express supported cases, followed by one `case _:` that raises an error identifying the unmatched value. Keep rejection handling in that catchall instead of branching out special-case exceptions.
- Use descriptive variable names, named predicates for compound case guards, and keyword class patterns when positional patterns obscure meaning. Apply this readability review to all match blocks in files changed by a PR.
- Keep changes limited to the requested scope. Do not perform incidental cleanup, remove useful docstrings, or reorganize modules and scripts that the PR does not extensively change, including conversion code.
- Apply function-order conventions only to new or extensively rewritten modules: constants and data types, public entry points, orchestration, then private helpers grouped by responsibility. Preserve existing structure elsewhere.
- Add defensive handling only for failures encountered in development or actual inputs. Contrived inputs and synthetic tests alone do not justify a guard. Surface data and code problems instead of silently repairing or discarding them.
- Use TigerStyle naming for variables introduced or renamed in the PR: put the subject or quantity first, followed by units and qualifiers, for example `latency_ms_max`. Keep the naming pass within the changed code.
- When a parameter's documentation conflicts with its name or implementation, surface the conflict to the user before deciding what to change.
- Add batching or resource-management parameters only when representative workloads establish a resource constraint.
- When unifying new output paths, prefer the dependency's existing behavior over changing its shared semantics. A difference introduced within an unmerged PR does not by itself justify changing the dependency's behavior for downstream users.
- Do not call the two decode directions "arms" (no `_arm` suffixes, no "decoder arm" prose). Use "decoder" or "direction"; "arm" is reserved for bandits and limbs.
- Do not preserve backwards compatibility unless the user explicitly asks for it. Prefer clean renames, direct migrations, and removing old paths or shims over compatibility layers. Do not document migration or reuse of old local experiment artifacts unless explicitly requested.
- Do not introduce silent fallbacks for required configuration. Access required config values directly so misconfiguration fails loudly. Specify inference decoder directions explicitly and reject `null` rather than inferring them from the model.
- Avoid defensive defaults that hide data, model, or training problems.
- Do not use `???` configuration placeholders. Supply meaningful defaults or require inputs explicitly through CLI arguments.
- Avoid using `getattr` to access required attributes. Fail loudly when required state is missing.
- Use Typer for new package CLIs and experiment entry points. Do not add new argparse-based CLIs; migrate existing CLI surfaces to Typer when refactoring them.
- Name experiment modules and result types for their concrete task or contents; avoid generic names such as `run.py`, `data.py` and `PanelData`.
- Every spectrum-format converter supports `--mode labeled` by default and `--mode spectra-only`. In labeled mode, one missing or invalid label aborts the entire input file before output is created or overwritten. Spectra-only mode discards all labels without parsing them; do not filter a subset of labels.

## Docstrings

Use NumPy-style docstrings for public functions, classes, and methods.

Explain scientific helpers in plain English in the module docstring: inputs, steps, outputs and limits.

If a docstring includes examples, make them complete and runnable, with all required imports and expected output. `pytest` tests them through `xdoctest`, which replaces the built-in `doctest` plugin.

## Testing

Use the pytest-based test suite. Prefer focused pytest runs while iterating, then run broader checks before finishing changes that affect imports, CLIs, data contracts, or training behavior.

```bash
uv run pytest <tests-or-files>   # focused; single-process, so it starts fast
make test                        # quick CPU-only lane over the whole suite
make test-cluster                # GPU and distributed lanes on SLURM
```

Testing guidelines:

- Put tests that import and exercise `experiments` modules in `tests/unit/experiments/` or `tests/integration/experiments/`, according to their scope. Use `metaproteomics/` for metaproteomics tests.
- Keep tests minimal and focused on repository logic and scaffolding. Mock external systems such as Submitit and DIA-NN at their boundaries; do not retest their execution or algorithms, or snapshot resource defaults. Prefer real lightweight helpers and temporary files over mocking internal call chains.
- For every test change, consolidate shared setup into fixtures and repeated test logic into `@pytest.mark.parametrize`. Preserve distinct regression cases, behavioral coverage, and assertion strength.
- Every test should assert meaningful behavior. Avoid retesting external library implementations; test the project's integration behavior.
- Avoid tests that only restate configuration values or repeat validation already covered elsewhere.
- Do not test figure rendering or layout. Verify figures by rendering them, and test the scientific calculations behind them.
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

- How to run on the cluster: `make test-cluster SITE=hyde|dais|raven|viper`, which supplies that site's partition and gres (presets derived from `config/hydra/launcher/`). `tests/test.sh` itself names no partition, account or QoS; `SBATCH_ARGS="..."` passes raw flags for a site with no preset, and an unrecognised `SITE` fails rather than quietly submitting to the default partition.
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

Before creating or editing publication figures, read the shared
[Publication figure guidelines](/fs/pool/pool-mann-borgwardt/alphanovo/figure_guidelines/AGENTS.md).
Use that file for journal requirements; the rules below describe project conventions.

- **Use shared settings.** Follow the shared article-type widths and caption-dependent height guidance;
  do not impose a universal height ceiling. Choose every canvas height explicitly and check caption
  fit at assembly.
  Use Arimo at 6 pt for standard text, with explicit 5 pt exceptions for dense panels and 7 pt bold,
  upright panel letters from `panel_label`. Use outward major/minor ticks, compact frameless legends,
  and line widths of 0.25–1 pt. Scatter `marker_areas` are in pt². Export at the shared DPI with a
  fixed canvas. Take every size from `plot_settings` (`font_sizes`, `axes`, `ticks`, `annotation`,
  `legend`, `linewidths`, `export`) rather than
  writing a number into a `fontsize=` argument; a magic `8.5` in one script is how the figure set drifts
  out of the band one panel at a time.
- **Compact by default.** Author each panel at the smallest `plot_settings.preset_sizes` width that holds
  its content at 5–7 pt, never below the `0.125` ratio. The ink bounding box fills **≥92% of both axes**.
  Measure it in a rasterized render, because `bbox_inches="tight"` does not trim padding inside an artist
  such as a legend.
- **Reserved space is measured at draw time.** Size each band and gap from the artist it holds, such as
  the rendered title, and size the page and place the content from one call.
- State the denominator wherever a rate is plotted, in the axis label, the panel title, or a bar label.
- **Panels are lettered in assembled figures.** Keep lettering as editable text
  separate from individual data panels.
- **Minimal figure text.** Keep essential labels in the artwork; move explanations and brief
  methodological context to separately maintained manuscript captions. Join label parts with
  words or spacing, not separator glyphs such as ·, ⋅, • or |.
- **Captions live outside code.** Do not store or generate manuscript figure captions in plotting
  code.
- **One style across the full set of figures.** Call `alphanovo.utils.figures.figure.apply_panel_style()` (Arimo, the
  Arial-metric sans) and take model colours, markers and display names from `panel_style`
  (`model_color`, `model_marker`, `MODEL_DISPLAY`, `MODEL_ORDER`). Never hard-code a per-script colour
  list and never patch font rcParams locally after applying a style — a model keeps one colour and one
  glyph across every panel it appears in. Arimo must be installed system-wide (not
  vendored); `alphanovo/utils/figures/figure.py` asserts it resolves and raises rather
  than falling back.
- Keep figure input and layout configurations in their experiment directory. Reserve `config/`
  for library workflows.
- Keep reusable colours, axis formatting and legend defaults in `alphanovo/utils/figures/`.
  Experiment modules supply data, labels and layout; reuse the shared styling helpers.
- **Figure 6 is the reference appearance.** Shared styling follows the approved Figure 6;
  Figure 3 and the DDA entrapment plots adopt it. All three are drawn first and then placed
  with `alphanovo/utils/figures/layout.py`, which measures ticks, labels and titles and sizes
  the boxes around them. Prefer deleting duplicate implementations to adding a plotting
  framework, and count shared code once when reporting reductions.
- Export editable PDFs and 300 dpi PNG previews; do not generate SVG outputs.
- **Keep vector text editable.** `pdf.fonttype: 42` and `ps.fonttype: 42` so labels stay selectable
  text in Illustrator.
- **Panels save at their figsize.** `savefig.bbox` stays unset: `"tight"` sizes output to the ink, so
  tiles authored at one width emit at several and no longer align when placed. `save_tile` raises when
  content overflows the canvas instead of silently clipping it.

## Logging

Use `loguru` for logging. Logs should go to standard output and to a file when adding or changing logging setup.
