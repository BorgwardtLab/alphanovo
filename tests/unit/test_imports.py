"""Test module imports to catch circular import issues.

These tests verify that the main entry points can be imported without
circular import errors, particularly in multi-process environments.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

ENTRY_POINTS = [
    "alphanovo.tokenizers",
    "alphanovo.runtime",
    "alphanovo.model.alphanovo",
    "alphanovo.model.decoder",
]


def _import_in_fresh_interpreter(module: str) -> subprocess.CompletedProcess[str]:
    """Import one module in an interpreter that has imported nothing else."""
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def fresh_import_results() -> dict[str, subprocess.CompletedProcess[str]]:
    """Import every entry point in its own fresh interpreter, all at once.

    Each module needs a process that has imported nothing else: a circular import can
    resolve in a warmed interpreter and still fail in a spawned worker, which is the
    failure these tests exist to catch. Importing all four in a single interpreter
    would let an earlier import satisfy a later one and hide exactly that bug, so the
    processes stay separate. They are launched concurrently instead of sequentially
    because each one spends its time blocked on ``import torch``, not on the CPU.

    Returns
    -------
    dict[str, subprocess.CompletedProcess[str]]
        Completed process per entry point in ``ENTRY_POINTS``.
    """
    with ThreadPoolExecutor(max_workers=len(ENTRY_POINTS)) as pool:
        results = pool.map(_import_in_fresh_interpreter, ENTRY_POINTS)
        return dict(zip(ENTRY_POINTS, results, strict=True))


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_import_in_fresh_subprocess(module, fresh_import_results):
    """Import an entry point in a fresh interpreter to catch circular imports.

    A fresh process is used because circular imports can succeed in an
    already-warmed interpreter but fail when workers are spawned (e.g. when
    spawning workers in multi-GPU training).
    """
    result = fresh_import_results[module]
    assert result.returncode == 0, f"Import failed for {module}: {result.stderr}"
