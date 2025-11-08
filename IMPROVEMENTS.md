# Improvements Backlog

A curated list of issues and enhancements that will make the codebase easier to use, test, and maintain.

## 1. Package Metadata & Dependencies

- `pyproject.toml:8-35` declares `dynamic = ["version"]` without a `[tool.setuptools.dynamic]` mapping or static `version`, so `uv build` / `pip wheel` fails. Decide on a single source of truth (e.g., `alphanovo.__version__`) and hook it up in `pyproject.toml`.
- The same block lists `argparse`, `torchvision`, `torchaudio`, etc., which do not appear anywhere else in the repository (`rg` only finds them here). Trim the dependency list to reduce install size and avoid unused wheels.

## 2. Onboarding Documentation

- `README.md:38-54` directs newcomers to run `python scripts/running.py` for training/debugging, but that file no longer exists—only `scripts/train.py`, `scripts/inference.py`, etc., remain. Update the README with the actual Hydra entry points (and optionally `uv run` equivalents) so new contributors do not hit a dead end.

## 3. Logging Configuration

- The requirement in `AGENTS.md` asks for Loguru output on both stdout and a log file. `scripts/train.py:24-39` wires this manually, yet `scripts/inference.py:17-48` leaves Loguru at its default configuration and most library modules never touch logging at all.
- Introduce a shared helper (e.g., `alphanovo/utils/logging.py`) that configures both sinks once. Have every CLI entry point and pytest’s `tests/conftest.py` call it to ensure consistent console + file logging everywhere.

## 4. Docstring Style & Doctests

- The test matrix enables `--xdoctest-modules --doctest-modules`, but key public APIs still use Google-style docstrings or lack runnable examples entirely (see `scripts/train.py:13-23`, `alphanovo/model/denovo.py:17-70`, `alphanovo/model/datamodule.py:171-210`).
- Convert docstrings to NumPy style with complete `Example` blocks (including imports and expected outputs) so documentation and docstring tests stay in sync.

## 5. Data Loading Ergonomics

- `alphanovo/dataset/dataset.py:21-24` globally disables every warning with `warnings.filterwarnings("ignore")`, which hides useful signals when parsing new HDF5 libraries. Replace this with targeted filters or remove it.
- `alphanovo/model/datamodule.py:171-210` exposes an `annotated` parameter that is never used inside `setup`, confusing anyone trying to configure unlabeled test data. Either honor the flag or drop it. While there, ensure `ResumableRandomSampler` gracefully handles iterable datasets without `__len__`.

## 6. Casanovo Prediction Truncation

- `alphanovo/model/casanovo.py:663-686` contains a long-standing TODO (“investigate why the last character of each prediction is missing”). The current implementation slices logits with `pred[:, :-1, :]`, guaranteeing the terminal token never contributes to the loss or metrics.
- Rework the forward pass (and add a regression test under `tests/`) so full-length predictions are trained/evaluated, or document why truncation is intentional if that is the case.
