# Agents Markdown specification.

This a file intended for AI coding agents to instruct them how to interact with this codebase.

## Compute

- **No local compute**: Do not run data processing, feature extraction, or any non-trivial compute on the login node. Use SLURM interactive sessions or batch jobs on compute nodes instead.
- **CPU jobs**: Use `p.hpcl94c` for all CPU-bound work (feature extraction, data processing, index building).
- **GPU jobs**: Use `rtx5000` for GPU-bound work (model training, TabPFN calibration).
- **Interactive testing**: When validating a script on a single project/file, use `srun --partition=p.hpcl94c --cpus-per-task=4 --mem=64G --time=01:00:00 --pty bash` to get an interactive shell on a compute node.

## SLURM Jobs

- **Never cancel or modify jobs you did not submit.** Only cancel jobs that you explicitly started in the current session. Other running jobs belong to the user or other processes.

## Git Commits and Pull Requests

- **No co-authorship**: Do not add yourself as a co-author on commits or PR descriptions.
- **Commit message format**: Use conventional commit syntax — `feat:`, `fix:`, `chore:`, `docs:`, `test:`, `refactor:`, etc. followed by a lowercase description. Example: `fix: use product for peptide confidence score`.
- **PR descriptions**: Keep them minimal—include only a summary of the changes and the motivation for the PR. Nothing else.

## Project management
We are using `uv` for managing dependencies.

## Worktrees

All git worktrees should be created in the `worktrees/` directory:

```bash
git worktree add worktrees/<branch-name> <branch>
```

## Code style

- **No useless comments**: Do not add comments that merely restate what the code does. Do not use section-separator comments (e.g. `# ------- section -------`).
- **Imports at the top**: All imports belong at the top of the file. Do not use inline/local imports unless strictly necessary to avoid circular dependencies.

## Docstrings

I want to use `numpy`-style docstrings.

## Testing

Use a `pytest`-based test suite. Make extensive use of fixtures, instead of setup and teardowns and variables created
locally. If you see the same types of variables created in different tests, make a fixture.

### Dead test code

When modifying or reviewing the test suite, check for dead test code and remove it:

- **Unused fixtures**: fixtures defined but never requested by any test function.
- **Duplicate fixtures**: fixtures that shadow a broader-scoped fixture in `conftest.py` with identical logic.
- **Unused imports**: imports only referenced by removed fixtures or tests.
- **Cosmetic tests**: tests that only produce visual output (e.g. plots) with no assertions.
- **Permanently skipped tests**: tests marked with `@pytest.mark.skip` that are never intended to run.
- **Dead data**: variables or dict keys computed in fixtures but never accessed by any test.

Every test should assert something meaningful about production behavior. If it doesn't, remove it.

### Docstring Testing

Docstring examples are automatically tested when running `pytest`. The test suite uses both `xdoctest` and Python's built-in `doctest` to verify examples.

**Requirements for testable docstring examples:**

1. **Include all necessary imports**:
   ```python
   Example
   -------
   >>> import torch
   >>> from alphanovo.model.encoder import SpectrumEncoder
   >>> encoder = SpectrumEncoder(dim_model=128)
   ```

2. **Show expected output**:
   ```python
   >>> x = torch.tensor([1, 2, 3])
   >>> x.sum()
   tensor(6)
   ```

3. **Keep examples simple and focused** on demonstrating core functionality

4. **Use complete, runnable code** - avoid placeholder comments like `# code here`

**Example template:**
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

**Running docstring tests:**
```bash
# Run all tests including docstring examples
pytest

# Run docstring tests for specific module
pytest alphanovo/tokenizers/tokenizers.py --xdoctest-modules -v
```

## Hydra Configuration

The `experiments/` directory is added to Hydra's config search path via the
`searchpath` directive in `config/config.yaml` (not a Python plugin). This
requires that all Hydra commands are run from the **project root** so the
relative path `file://experiments` resolves correctly.

## Logging

Use `loguru` for logging. I want the logs in the standard output and a file.

## Multi-GPU Support

The pipeline is designed to run on multiple GPUs using PyTorch Lightning's distributed training capabilities.

### Real-hardware distributed testing (preferred)

When adding or debugging distributed logic (DDP, NCCL collectives, `sync_dist=True` logging), prefer tests that run
on **real GPUs** and **skip automatically** when the required hardware/backends are not available.

- **How to run on the cluster**: submit `tests/test.sh` (it requests 2 GPUs and runs `pytest` there).
- **How tests should behave on non-GPU machines/CI**: use `pytest.mark.skipif(...)` to skip when:
  - `torch.cuda.is_available()` is false, or `torch.cuda.device_count() < 2`
  - `torch.distributed` is unavailable, or `torch.distributed.is_nccl_available()` is false
- **Why**: Many distributed deadlocks only reproduce under NCCL on real hardware; skipping keeps local runs fast.

Note
----
`tests/test.sh` exports `DDP_TIMEOUT_SECONDS=300` to fail fast on distributed deadlocks/timeouts during
hardware runs.

### Metrics

All metrics inherit from `torchmetrics.Metric` and are designed to work correctly in distributed training environments:

- **Distributed Reduction**: Each metric's state variables use the `dist_reduce_fx` parameter to specify how values should be aggregated across GPUs:
  - `sum`: Aggregates counts, distances, and error rates (e.g., `PeptideRecovery`, `MassER`)
  - `cat`: Concatenates per-sequence results before computing final metrics (e.g., `AminoAcidMetric`)

- **Device Placement**: Tensors are kept on their original device (GPU) during metric updates. Do NOT move tensors to CPU before updating metrics, as this breaks distributed synchronization.

- **Synchronization**: The `sync_dist=True` flag in PyTorch Lightning's `self.log()` ensures metrics are properly synchronized across all processes.

### Testing Multi-GPU Consistency

The test suite includes comprehensive multi-GPU tests (in `tests/test_metrics.py`) that verify:
1. Metrics return identical values when run on a single GPU vs split across multiple GPUs
2. The `dist_reduce_fx` parameter correctly aggregates state across devices
3. Device placement is handled correctly

These tests are automatically skipped if fewer than 2 GPUs are available.

### Best Practices

When implementing new metrics:
1. Use `self.add_state(name, default=..., dist_reduce_fx="sum"|"cat")` for all state variables
2. Keep tensors on their original device during `update()` - don't move to CPU
3. Add corresponding multi-GPU consistency tests
4. Document the distributed training behavior in the metric's docstring
5. Avoid using `getattr` to access attributes. We want things to fail if they are not accessible, we don't want it to go on without knowing something is misconfigured.
6. No silent fallbacks or defensive defaults. If a config value is required, access it directly (`self.config.model.x`) rather than `.get("x", default)`. Misconfiguration should crash, not silently degrade.

## Experiments Directory (`experiments/new_benchmark/`)

This directory contains benchmark experiment code that is **not part of the main AlphaNovo library**.

### Design Principles

- **No backwards compatibility**: This is experimental code. Feel free to refactor, rename, or delete files as needed without worrying about breaking existing workflows.
- **Isolated environments**: Different parts of the pipeline may use separate virtual environments. Each environment should be documented in the README.
- **Self-contained**: Scripts should be runnable independently with clear CLI interfaces.
