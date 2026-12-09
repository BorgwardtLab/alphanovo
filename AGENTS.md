# Repository guidance

This repository contains `alphanovo`, a deep learning project for de novo peptide sequencing.

Clarify ambiguous or high-impact decisions with concrete trade-offs before implementing them.
Focus on technical implementation; leave product and scientific decisions to the user.
Persist user guidance that applies to future conversations in the relevant instructions.
Put local rules in the narrowest applicable `AGENTS.md`, such as `experiments/<experiment>/AGENTS.md`,
and keep root guidance applicable across branches.
Keep reasoning focused on constraints, failure modes, evidence, and next steps.

## Project context

- `alphanovo/dataset/`: loading, preprocessing, transforms, and collation.
- `alphanovo/model/`, `alphanovo/runtime/`: models, training, evaluation, decoding, and runtime controllers.
- `alphanovo/tokenizers/`, `alphanovo/peptides/`: tokenization and peptide chemistry.
- `alphanovo/utils/`, `alphanovo/constants/`: shared helpers and constants.
- `alphanovo/entrapment/`: entrapment panels, controls, estimators, and accepted-PSM readers.
- `config/`, `experiments/`, `scripts/`: shared configuration, experiment overrides, and entry points.
- `tests/`: tests and small portable fixtures under `tests/test_data/`.
- `nbs/`, `docs/`: notebooks and documentation.

Update relevant documentation when changing repository organization, public workflows,
entry points, or major data/model flow.

`alphanovo-baselines` formats external model predictions and invokes AlphaNovo’s shared benchmark scorer.
Do not require baseline annotations to fit AlphaNovo's training alphabet.
Prediction loading ignores supplied peptide labels; supervised evaluation remains strict.
Labeled conversion fails the affected file on invalid supplied labels; spectra-only
conversion explicitly discards all labels.
Planning and review documents under `docs/` remain local unless explicitly requested for versioning.

## Environment

Use `uv` to manage dependencies, interpreters, and environments. Avoid ad hoc environment
or `PYTHONPATH` setup. Keep `pyproject.toml` and `uv.lock` in sync when changing dependencies.

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format .
uv run ty check
```

Run Hydra commands from the project root so `file://experiments` resolves correctly.
Use `pyprojroot.here()` for repository discovery.

## SLURM jobs

- Never modify jobs you did not submit; cancel only jobs you started in the current session.
- Submit through `sbatch`; never SSH to partition names. Submit independent jobs in parallel unless told otherwise.
- Give every SLURM job a descriptive name identifying its experiment and stage.
- Prefer failure/completion events and scheduler dependencies over periodic polling and custom relaunch wrappers.
- Estimate resources, start small when uncertain, and adapt to availability and site policy. Explain resource bottlenecks.
- Reuse Hydra/Submitit entry points and shared launchers. Keep one launcher preset per cluster and partition; use overrides for workload resources and shared debug settings.
- Name jobs by their purpose, not by script filename.
- Test representative edge cases before scaling; use job arrays or pack related checks into one allocation.
- Keep job-specific commands, paths and resource overrides beside their workflows under `experiments/`; reserve `config/` for reusable defaults and shared launchers.
- Document experiment launch commands.

## Git and worktrees

- Run commit hooks normally; a request to commit does not authorize bypassing them.
- Use conventional commits with lowercase descriptions, such as `fix: preserve peptide labels`.
- Stage only requested changes. Do not include unrelated modifications or co-author attribution.
- Keep PR descriptions focused on changes and motivation; omit tool or agent promotional markers.
- During rebases/merges, leave `uv.lock` unchanged unless explicitly asked to modify it.
- Create worktrees under `worktrees/`, based on `main` unless specified otherwise:

```bash
git worktree add worktrees/<branch-name> -b <branch-name> main
```

## Implementation

- Prefer explicit, readable code and follow nearby conventions. Avoid incidental cleanup, renaming, or reorganization outside the requested scope.
- Reuse project helpers and dependency APIs before adding abstractions. Add code for concrete requirements; introduce batching or resource controls only when representative workloads establish a need.
- Use descriptive names with units and qualifiers after the quantity, such as `latency_ms_max`, and concrete types for known contracts.
- Keep imports at module scope, without type-only guards. Use the project's Python 3.12+ typing conventions.
- Keep shared constants in `alphanovo/constants/` and reusable logic in shared modules.
- Prefer refactoring over lint suppression; retain exceptions only with a specific justification.
- Add defensive handling for observed failures or actual inputs. Do not hide data, model, or training problems through defaults, silent repairs, or discarded data.
- Access required configuration and attributes directly so missing state fails loudly. Supply meaningful defaults or explicit required CLI inputs rather than placeholders.
- Raise descriptive errors with enough context to diagnose the failure. Clarify conflicts between a parameter's documentation and implementation before changing its meaning; correct an inaccurate docstring rather than renaming the parameter.
- In functions you change, assert meaningful preconditions and postconditions for both required and forbidden states. Avoid trivial checks and unrelated assertion sweeps.
- Prefer dependency behavior when integrating output paths; avoid changing shared semantics to accommodate an unmerged implementation.
- Use direct migrations rather than compatibility layers unless requested. Do not add migration guidance for old local experiment artifacts unless requested.
- Edit implementations in place under stable names, without numbered suffixes or parallel versioned copies, and remove superseded implementations after verification. Keep real model, dataset, dependency and schema/cache version fields.
- Cite copied or adapted code beside it with the upstream project, function and a commit-pinned link. Preserve existing attribution and note local changes.
- When reworking a mechanism, write the result as if it had been designed from the ground up: one code path and one owner for shared state, without mode switches or renaming tables that keep the earlier design alive beside the new one.
- Use Typer for new CLIs and migrate existing argparse interfaces when refactoring them.
- Use `loguru`; when changing logging setup, send logs to standard output and a file.

## Documentation

Write concise, direct scientific descriptions. READMEs should explain purpose, key terms,
and the main entry point. Document repository-specific behavior without repeating code,
configuration inventories, or dependency documentation.

Comments and docstrings should explain intent, scientific assumptions, inputs, and limitations.
Avoid restating code or recording transient measurements; put measurements in commit or PR descriptions.
Use NumPy-style docstrings for public APIs and keep small data-type docstrings brief.
In user-facing text, name what entries represent (spectra, PSMs, peptides, samples, runs) instead of
unqualified "rows", and distinguish unique entities from repeated benchmark entries. Reserve "publish"
for papers and public releases; name local operations with concrete verbs such as write, save, export or copy.
Examples must be runnable with imports and expected output; pytest checks them through `xdoctest`.

## Testing

Run focused pytest tests while iterating, then broader checks for changes to imports,
CLIs, data contracts, or training behavior:

```bash
uv run pytest <tests-or-files>
make test
make test-cluster SITE=<site>
```

- Assert meaningful repository behavior. Avoid retesting dependencies, restating configuration, or duplicating coverage.
- Mock external systems at their boundaries; prefer lightweight real helpers and temporary files to internal mocks.
- Share setup through fixtures and repeated cases through parametrization while preserving distinct regression coverage.
- Remove dead or redundant test code encountered in changed tests. Keep tests deterministic and independent of large local datasets unless explicitly marked/skipped.
- Put experiment tests under `tests/unit/experiments/` or `tests/integration/experiments/` according to scope.
- Keep the automated test surface small. Verify figures by rendering them; test their scientific calculations, populations and data contracts rather than rendering or layout.
- Verify distributed behavior on real hardware and skip when required devices or backends are unavailable. Use timeouts to catch deadlocks.

## Distributed metrics

All metrics inherit from `torchmetrics.Metric` and must work in distributed training.
Register state with `self.add_state` and an appropriate distributed reduction.
Keep update tensors on their original device and use `sync_dist=True` when logging requires
cross-process synchronization. Add multi-GPU consistency tests for new metrics and document
their distributed behavior.

## Data and artifacts

- Do not write outside this repository without explicit instruction and confirmation. External paths may be read for reference when explicitly requested.
- Keep raw data, datasets, checkpoints, logs, run outputs, caches, and environments out of git unless explicitly requested and appropriate. Requested run artifacts should be small.
- Make artifact output paths configurable and default to ignored directories.
- Keep real-data test fixtures tiny and portable under `tests/test_data/`.
- Use configured input paths and explicit stage dependencies. Add provenance machinery only when requested; keep scientific validation separate from file provenance.
- Preserve frozen deployed sources and run artifacts on the pool during repository changes; use Git history rather than versioned source archives.

## Figures

Before creating or editing publication figures, read the shared
[publication figure guidelines](/fs/pool/pool-mann-borgwardt/alphanovo/figure_guidelines/AGENTS.md).
Use shared styling and model identities, measure layouts, and verify rendered output.
Keep vector text editable and put no notes in figure artwork. State rate denominators and other
explanations in manuscript captions, maintained outside code.
Keep experiment data and layout configuration with the experiment, and reusable styling in
`alphanovo/utils/figures/`.
Use shared `plot_settings` and `apply_panel_style()`, and take model colours and markers from
`alphanovo/utils/figures/baselines.py`. Author compact panels at the smallest suitable preset width,
set canvas heights explicitly and place panels with the shared layout helpers. Check ink coverage and
canvas overflow, keep artwork text minimal and save panels at their authored size. Export editable PDFs
and PNG previews at the shared DPI; do not generate SVG.
