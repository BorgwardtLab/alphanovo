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
    from alphanovo.tokenizers import Alphabet, BatchConverter

    assert Alphabet is not None
    assert BatchConverter is not None


def test_runner_import_chain():
    """Test the full import chain used by scripts/train.py.

    This replicates the import that scripts/train.py does:
        from alphanovo.runner import ModelRunner

    Which triggers a long import chain that can fail with circular imports.
    """
    from alphanovo.runner import ModelRunner

    assert ModelRunner is not None


def test_model_import_chain():
    """Test importing the main model classes."""
    from alphanovo.model.alphanovo import AlphaNovo, InferenceOutput
    from alphanovo.model.decoder import PeptideDecoder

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
sys.exit(0 if __import__('alphanovo.runner', fromlist=['ModelRunner']) else 1)
"""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Import failed in subprocess: {result.stderr}"


def test_tokenizers_internal_imports_use_direct_paths():
    """Verify that tokenizers submodules use direct imports to avoid cycles.

    Within the tokenizers package, imports should go directly to submodules
    (e.g., from alphanovo.tokenizers.tokenizers import Alphabet) rather than
    through the package __init__.py (e.g., from alphanovo.tokenizers import Alphabet).
    """
    import ast

    from pyprojroot import here

    converters_path = here() / "alphanovo" / "tokenizers" / "converters.py"

    with open(converters_path) as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):  # noqa: SIM102
            # Check that converters.py doesn't import from alphanovo.tokenizers (package)
            # It should import from alphanovo.tokenizers.tokenizers (submodule)
            if node.module == "alphanovo.tokenizers":
                imported_names = [alias.name for alias in node.names]
                raise AssertionError(
                    f"converters.py should not import {imported_names} from "
                    f"'alphanovo.tokenizers' (package). Use direct import from "
                    f"'alphanovo.tokenizers.tokenizers' instead to avoid circular imports."
                )
