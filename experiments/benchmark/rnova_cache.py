"""Lightweight records for explicitly managed reusable RNoVA products."""

import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(help="Record RNoVA products and check their completeness.")
RUNTIME_SCHEMA_VERSION = 2
CACHE_SCHEMA_VERSION = 3


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"manifest must contain a JSON object: {path}")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _git_state(repository: Path) -> dict[str, str]:
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git executable not found")
    commit = subprocess.run(  # noqa: S603 - fixed git subcommands; repository is a local path
        [git, "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"path": str(repository.resolve()), "commit": commit}


def _runtime_value(env_dir: Path, flash_attn_version: str, gpu_arch: str) -> dict[str, Any]:
    rnova = env_dir / "RNovA"
    path_searcher = rnova / "RNovA_PathSearcher_Inference"
    seq_filler = rnova / "RNovA_SeqFiller_Inference"
    return {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "path": str(env_dir.resolve()),
        "repositories": {
            "rnova": _git_state(rnova),
            "path_searcher": _git_state(path_searcher),
            "seq_filler": _git_state(seq_filler),
        },
        "artifacts": {
            "path_searcher_checkpoint": str((path_searcher / "save/rnova.pt").resolve()),
            "seq_filler_checkpoint": str((seq_filler / "save/rnova.pt").resolve()),
            "pixi_lock": str((env_dir.parent / "pixi.lock").resolve()),
        },
        "flash_attn_version": flash_attn_version,
        "gpu_arch": gpu_arch,
    }


def _inputs(source: Path, runtime_manifest: Path, runner: Path) -> dict[str, str]:
    return {
        "source": str(source.resolve()),
        "runtime_manifest": str(runtime_manifest.resolve()),
        "runner": str(runner.resolve()),
    }


def _pin_value(
    source: Path,
    staged: Path,
    candidate: Path,
    runtime_manifest: Path,
    runner: Path,
) -> dict[str, Any]:
    artifacts = {
        "staged": staged,
        "candidate": candidate,
        "filled": candidate.with_name("filled_peptides.csv"),
        "candidate_evidence": candidate.with_name("candidate_evidence.json"),
    }
    for path in artifacts.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing discovery product: {path}")
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "kind": "pin",
        "inputs": _inputs(source, runtime_manifest, runner),
        "artifacts": {name: str(path.resolve()) for name, path in artifacts.items()},
    }


def _csv_rows(path: Path) -> int:
    try:
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if next(reader, None) != ["title", "sequence", "score"]:
                raise ValueError(f"prediction CSV has non-native header: {path}")
            rows = 0
            for row in reader:
                if len(row) != 3:
                    raise ValueError(f"prediction rows must contain exactly three CSV fields: {path}")
                rows += 1
    except csv.Error as error:
        raise ValueError(f"malformed native CSV {path}: {error}") from error
    return rows


def _spectrum_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.startswith(b"BEGIN IONS"))


def _output_value(  # noqa: PLR0913 - record has six independent artifact paths
    source: Path,
    output: Path,
    runtime_manifest: Path,
    runner: Path,
    candidate: Path | None,
    pin_manifest: Path | None,
) -> dict[str, Any]:
    inputs = _inputs(source, runtime_manifest, runner)
    if candidate is not None:
        inputs["candidate"] = str(candidate.resolve())
    if pin_manifest is not None:
        inputs["pin_manifest"] = str(pin_manifest.resolve())
    rows = _csv_rows(output)
    expected_rows = _spectrum_count(source)
    if rows != expected_rows:
        raise ValueError(f"output/source row mismatch: {output} has {rows}, {source} has {expected_rows}")
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "kind": "prediction",
        "inputs": inputs,
        "artifact": {"path": str(output.resolve()), "rows": rows},
    }


def _product_status(expected: dict[str, Any], manifest: Path) -> tuple[bool, str]:
    """Check a managed product record, not the bytes of its producer or inputs."""
    try:
        observed = _read_json(manifest)
    except (OSError, TypeError, ValueError) as error:
        return False, f"unreadable product record {manifest}: {error}"
    if observed.get("kind") != expected["kind"]:
        return False, f"unexpected product kind: {manifest}"
    if expected["kind"] == "prediction":
        artifact = observed.get("artifact")
        if not isinstance(artifact, dict) or artifact.get("rows") != expected["artifact"]["rows"]:
            return False, f"prediction row count differs from its record: {manifest}"
    inputs = observed.get("inputs", {})
    if not isinstance(inputs, dict):
        return False, f"invalid product input paths: {manifest}"
    for key in ("source", "candidate"):
        if key in inputs and inputs[key] != expected["inputs"].get(key):
            return False, f"product {key} path differs from the requested input: {manifest}"
    return True, "complete"


def _report_status(*, valid: bool, detail: str) -> None:
    typer.echo(detail)
    if not valid:
        raise typer.Exit(1)


@app.command("runtime-manifest")
def runtime_manifest(
    env_dir: Path,
    output: Path,
    flash_attn_version: str = typer.Option(...),
    gpu_arch: str = typer.Option(...),
) -> None:
    """Record RNoVA runtime paths, revisions, and configuration without inventorying it."""
    _write_json_atomic(output, _runtime_value(env_dir, flash_attn_version, gpu_arch))
    typer.echo(f"wrote {output}")


@app.command("write-pin")
def write_pin(  # noqa: PLR0913 - CLI exposes each product explicitly
    source: Path,
    staged: Path,
    candidate: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
) -> None:
    """Record a pinned vocabulary after all discovery products are complete."""
    _write_json_atomic(manifest, _pin_value(source, staged, candidate, runtime, runner))
    typer.echo(f"wrote {manifest}")


@app.command("check-pin")
def check_pin(  # noqa: PLR0913 - CLI exposes each product explicitly
    source: Path,
    staged: Path,
    candidate: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
) -> None:
    """Check required discovery products in an explicitly managed pin directory."""
    try:
        expected = _pin_value(source, staged, candidate, runtime, runner)
    except (OSError, KeyError, TypeError, ValueError) as error:
        _report_status(valid=False, detail=str(error))
        return
    valid, detail = _product_status(expected, manifest)
    _report_status(valid=valid, detail=detail)


@app.command("write-output")
def write_output(  # noqa: PLR0913 - CLI exposes each product explicitly
    source: Path,
    output: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
    candidate: Path | None = typer.Option(None),
    pin_manifest: Path | None = typer.Option(None),
) -> None:
    """Record a complete single-species or per-chunk prediction CSV."""
    _write_json_atomic(manifest, _output_value(source, output, runtime, runner, candidate, pin_manifest))
    typer.echo(f"wrote {manifest}")


@app.command("check-output")
def check_output(  # noqa: PLR0913 - CLI exposes each product explicitly
    source: Path,
    output: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
    candidate: Path | None = typer.Option(None),
    pin_manifest: Path | None = typer.Option(None),
) -> None:
    """Check prediction/source row counts and the managed product record."""
    try:
        expected = _output_value(source, output, runtime, runner, candidate, pin_manifest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        _report_status(valid=False, detail=str(error))
        return
    valid, detail = _product_status(expected, manifest)
    _report_status(valid=valid, detail=detail)


if __name__ == "__main__":
    app()
