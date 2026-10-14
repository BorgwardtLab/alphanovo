"""Keep experiment outputs outside every resolved scientific input tree."""

import glob
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_INPUT_ITEMS = 65536


def input_roots(patterns: list[Any]) -> set[Path]:
    """Resolve scalar, grouped and list-valued native input selections without recursion."""
    pending = list(patterns)
    roots: set[Path] = set()
    for _ in range(MAX_INPUT_ITEMS):
        if not pending:
            break
        value = pending.pop()
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, Sequence) and not isinstance(value, str):
            pending.extend(value)
        elif isinstance(value, (str, Path)):
            matches = glob.glob(str(value), recursive=False)
            if not matches or len(matches) > MAX_INPUT_ITEMS:
                raise ValueError(
                    f"Scientific input pattern has no files or exceeds its bound: {value}"
                )
            for match in matches:
                path = Path(match).resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"Scientific input must be a regular file: {path}")
                roots.add(path.parent)
        else:
            raise TypeError("Scientific input paths require strings, lists or groups")
        if len(pending) > MAX_INPUT_ITEMS or len(roots) > MAX_INPUT_ITEMS:
            raise ValueError("Scientific input traversal exceeds its supported bound")
    else:
        raise ValueError("Scientific input traversal exceeds its supported bound")
    assert roots
    assert not pending
    return roots


def validate_output_directory(output: Path, train: Any, valid: Any, residues: Path) -> Path:
    """Reject overlapping or indirect output paths before creating logs or directories."""
    resolved = output.resolve()
    residue_root = residues.resolve(strict=True).parent
    protected = input_roots([train, valid]) | {residue_root}
    manifest = residue_root / "conversion_manifest.json"
    if manifest.exists():
        content = json.loads(manifest.read_text())
        for key in ("source_root", "validation_root"):
            protected.add(Path(content[key]).resolve(strict=True))
    for source in protected:
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError(f"Experiment output overlaps a read-only input tree: {source}")
    assert resolved not in protected
    assert resolved.is_absolute()
    return resolved
