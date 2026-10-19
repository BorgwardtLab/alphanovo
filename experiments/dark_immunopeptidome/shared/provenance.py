"""Compact input, code and font records for the two reproduction commands."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def digest(path: Path) -> str:
    """Return a file's SHA-256."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record_build(path: Path, inputs: list[Path], fonts: tuple[Path, ...] = ()) -> None:
    """Record the files actually read and the loaded repository code."""
    source_files = {
        Path(module.__file__).resolve()
        for name, module in sys.modules.items()
        if name.startswith(("alphanovo.", "experiments.dark_immunopeptidome")) and module.__file__ is not None
    }
    source_files.update((Path("uv.lock").resolve(), Path(sys.argv[0]).resolve()))
    record = {
        "command": sys.argv,
        "revision": subprocess.check_output([shutil.which("git"), "rev-parse", "HEAD"], text=True).strip(),  # noqa: S603
        "inputs": {str(p.resolve()): digest(p) for p in sorted(set(inputs))},
        "code": {str(p): digest(p) for p in sorted(source_files)},
        "fonts": {str(p.resolve()): digest(p) for p in fonts},
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
