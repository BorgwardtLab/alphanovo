"""Test module imports to catch circular import issues.

These tests verify that the main entry points can be imported without
circular import errors, particularly in multi-process environments.
"""

import subprocess
import sys

import pytest

ENTRY_POINTS = [
    "alphanovo.tokenizers",
    "alphanovo.runtime",
    "alphanovo.model.alphanovo",
    "alphanovo.model.decoder",
]


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_import_in_fresh_subprocess(module):
    """Import an entry point in a fresh interpreter to catch circular imports.

    A fresh process is used because circular imports can succeed in an
    already-warmed interpreter but fail when workers are spawned (e.g. when
    spawning workers in multi-GPU training).
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Import failed for {module}: {result.stderr}"
