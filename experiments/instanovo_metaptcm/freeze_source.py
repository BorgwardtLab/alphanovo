"""Create a complete package snapshot that stays unchanged while jobs use it."""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from experiments.instanovo_metaptcm.recovery_io import (
    atomic_write_json,
    file_sha256,
    fsync_directory,
)

app = typer.Typer(pretty_exceptions_enable=False)
MAX_SOURCE_FILES = 256


def source_paths(root: Path) -> list[Path]:
    """Select executable/configuration files and the converter's import closure."""
    experiment = root / "experiments/instanovo_metaptcm"
    paths = []
    for pattern in (
        "*.py",
        "*.sbatch",
        "*.toml",
        "uv.lock",
        "README.md",
        "config/*.yaml",
        "tests/*.py",
    ):
        paths.extend(experiment.glob(pattern))
    paths.extend((root / "alphanovo/constants").glob("*"))
    paths.append(root / "alphanovo/__init__.py")
    paths.append(root / "tests/unit/test_instanovo_metaptcm_conversion.py")
    paths = sorted({path for path in paths if path.is_file()})
    if not 1 <= len(paths) <= MAX_SOURCE_FILES:
        raise ValueError("Source snapshot file count is outside the supported bounds")
    return paths


def verify_snapshot(root: Path) -> dict:
    """Reject a changed or incomplete executable snapshot before launching jobs."""
    manifest = json.loads((root / "source_manifest.json").read_text())
    files = manifest["files"]
    if manifest["schema_version"] != 1 or not 1 <= len(files) <= MAX_SOURCE_FILES:
        raise ValueError("Invalid source snapshot manifest")
    for relative, expected in files.items():
        path = root / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or path.is_symlink():
            raise ValueError("Snapshot entries must be direct, local files")
        if file_sha256(path) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    return manifest


def freeze(root: Path, output: Path) -> dict:
    """Publish a new snapshot only after every copied file passes its content hash."""
    root = root.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise FileExistsError("A source snapshot cannot overwrite an existing directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        files = {}
        for source in source_paths(root):
            relative = source.relative_to(root)
            expected = file_sha256(source)
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            if file_sha256(destination) != expected or file_sha256(source) != expected:
                raise ValueError(f"Source changed while freezing: {relative}")
            with destination.open("rb") as stream:
                os.fsync(stream.fileno())
            fsync_directory(destination.parent)
            files[str(relative)] = expected
        manifest = {"schema_version": 1, "files": files}
        atomic_write_json(staging / "source_manifest.json", manifest)
        verify_snapshot(staging)
        os.rename(staging, output)
        fsync_directory(output.parent)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


@app.command()
def main(output_dir: Annotated[Path, typer.Option()], verify: bool = False) -> None:
    """Freeze this experiment, or verify an existing frozen package snapshot."""
    manifest = (
        verify_snapshot(output_dir)
        if verify
        else freeze(Path(__file__).resolve().parents[2], output_dir)
    )
    print(
        json.dumps(
            {"output_dir": str(output_dir), "verified_files": len(manifest["files"])},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    app()
