"""Test module imports to catch circular import issues.

These tests verify that the main entry points can be imported without
circular import errors, particularly in multi-process environments.
"""

import subprocess
import sys


def test_tokenizers_import_no_circular_dependency():
    """Test that tokenizers module can be imported without circular imports.

    This test catches the circular import issue where:
    - tokenizers/__init__.py imports from converters.py
    - converters.py imports Alphabet from tokenizers (via __init__.py)

    The fix is to use direct imports from submodules within the tokenizers package.
    """
    from alphanovo.tokenizers import Alphabet, BatchConverter  # noqa: PLC0415

    assert Alphabet is not None
    assert BatchConverter is not None


def test_model_controller_import_chain():
    """Test the full import chain used by scripts/train.py.

    This replicates the import that scripts/train.py does:
        from alphanovo.runtime import ModelController

    Which triggers a long import chain that can fail with circular imports.
    """
    from alphanovo.runtime import ModelController  # noqa: PLC0415

    assert ModelController is not None


def test_model_import_chain():
    """Test importing the main model classes."""
    from alphanovo.model.alphanovo import AlphaNovo, InferenceOutput  # noqa: PLC0415
    from alphanovo.model.decoder import PeptideDecoder  # noqa: PLC0415

    assert AlphaNovo is not None
    assert InferenceOutput is not None
    assert PeptideDecoder is not None


def test_import_in_fresh_subprocess():
    """Test imports in a fresh Python process to catch import order issues.

    This is important because circular imports can sometimes work in an
    existing interpreter but fail in a fresh process (like when spawning
    workers in multi-GPU training).
    """
    code = """
import sys
sys.exit(0 if __import__('alphanovo.runtime', fromlist=['ModelController']) else 1)
"""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Import failed in subprocess: {result.stderr}"
