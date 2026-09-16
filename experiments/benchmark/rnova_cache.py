"""Content-addressed provenance for resumable RNoVA artifacts."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(help="Create and validate content-addressed RNoVA cache manifests.")
RUNTIME_SCHEMA_VERSION = 1
CACHE_SCHEMA_VERSION = 2
IMPLEMENTATION_ARTIFACTS = tuple(
    Path(__file__).resolve().with_name(name)
    for name in (
        "rnova_resumable.sbatch",
        "rnova_finalize.sbatch",
        "rnova_chunk.py",
        "rnova_cache.py",
        "rnova_candidates.py",
    )
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_json(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _implementation_digest() -> str:
    artifacts = {path.name: _sha256(path) for path in IMPLEMENTATION_ARTIFACTS}
    return _digest_json(artifacts)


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
    diff = subprocess.run(  # noqa: S603 - fixed git subcommands; repository is a local path
        [git, "-C", str(repository), "diff", "--binary", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    return {"commit": commit, "tracked_diff_sha256": hashlib.sha256(diff).hexdigest()}


def _runtime_value(env_dir: Path, flash_attn_version: str, gpu_arch: str) -> dict[str, Any]:
    rnova = env_dir / "RNovA"
    path_searcher = rnova / "RNovA_PathSearcher_Inference"
    seq_filler = rnova / "RNovA_SeqFiller_Inference"
    site_packages = env_dir.parent / ".pixi/envs/rnova/lib/python3.11/site-packages"
    flash_files = [
        *sorted(site_packages.glob("flash_attn_2_cuda*.so")),
        *sorted(site_packages.glob(f"flash_attn-{flash_attn_version}.dist-info/METADATA")),
    ]
    artifacts = {
        "path_searcher_checkpoint": path_searcher / "save/rnova.pt",
        "seq_filler_checkpoint": seq_filler / "save/rnova.pt",
        "pixi_lock": env_dir.parent / "pixi.lock",
        **{f"flash_attn:{path.name}": path for path in flash_files},
    }
    extensions = sorted((seq_filler / "data").glob("knapsack_build*.so"))
    if not extensions:
        raise FileNotFoundError(f"no built SeqFiller knapsack extension in {seq_filler / 'data'}")
    if len(flash_files) != 2:
        raise FileNotFoundError(f"expected flash-attn {flash_attn_version} metadata and extension in {site_packages}")
    missing = [str(path) for path in artifacts.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"RNoVA runtime artifact(s) missing: {missing}")

    return {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "repositories": {
            "rnova": _git_state(rnova),
            "path_searcher": _git_state(path_searcher),
            "seq_filler": _git_state(seq_filler),
        },
        "artifacts": {
            **{name: _sha256(path) for name, path in artifacts.items()},
            "knapsack_extensions": {path.name: _sha256(path) for path in extensions},
        },
        "flash_attn_version": flash_attn_version,
        "gpu_arch": gpu_arch,
    }


def _base_identity(source: Path, runtime_manifest: Path, runner: Path) -> dict[str, Any]:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_sha256": _sha256(source),
        "runtime_manifest_sha256": _sha256(runtime_manifest),
        "runner_sha256": _sha256(runner),
        "implementation_sha256": _implementation_digest(),
    }


def _pin_value(
    source: Path,
    staged: Path,
    candidate: Path,
    runtime_manifest: Path,
    runner: Path,
) -> dict[str, Any]:
    identity = _base_identity(source, runtime_manifest, runner)
    return {
        "kind": "pin",
        "cache_key": _digest_json(identity),
        "identity": identity,
        "artifacts": {
            "staged_sha256": _sha256(staged),
            "candidate_sha256": _sha256(candidate),
            "filled_sha256": _sha256(candidate.with_name("filled_peptides.csv")),
            "candidate_evidence_sha256": _sha256(candidate.with_name("candidate_evidence.json")),
        },
    }


def _csv_rows(path: Path) -> int:
    with path.open("rb") as handle:
        lines = sum(1 for _ in handle)
    return max(0, lines - 1)


def _spectrum_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.startswith(b"BEGIN IONS"))


def _output_value(  # noqa: PLR0913 - manifest identity has six independent artifacts
    source: Path,
    output: Path,
    runtime_manifest: Path,
    runner: Path,
    candidate: Path | None,
    pin_manifest: Path | None,
) -> dict[str, Any]:
    identity = _base_identity(source, runtime_manifest, runner)
    if candidate is not None:
        identity["candidate_sha256"] = _sha256(candidate)
    if pin_manifest is not None:
        pin = _read_json(pin_manifest)
        identity["pin_cache_key"] = pin["cache_key"]
        identity["pin_manifest_sha256"] = _sha256(pin_manifest)

    rows = _csv_rows(output)
    expected_rows = _spectrum_count(source)
    if rows != expected_rows:
        raise ValueError(f"output/source row mismatch: {output} has {rows}, {source} has {expected_rows}")
    return {
        "kind": "prediction",
        "cache_key": _digest_json(identity),
        "identity": identity,
        "artifact": {"sha256": _sha256(output), "rows": rows},
    }


def _validate(expected: dict[str, Any], manifest: Path) -> tuple[bool, str]:
    if not manifest.is_file():
        return False, f"missing manifest: {manifest}"
    try:
        observed = _read_json(manifest)
    except (OSError, TypeError, ValueError) as error:
        return False, f"unreadable manifest {manifest}: {error}"
    if observed != expected:
        return False, f"manifest does not match current inputs/runtime: {manifest}"
    return True, "valid"


def _report_validation(*, valid: bool, detail: str) -> None:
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
    """Fingerprint the complete RNoVA software, lockfile, and model runtime."""
    value = _runtime_value(env_dir, flash_attn_version, gpu_arch)
    _write_json_atomic(output, value)
    typer.echo(f"wrote {output}: {_digest_json(value)}")


@app.command("validate-runtime")
def validate_runtime(env_dir: Path, manifest: Path) -> None:
    """Reject a runtime whose current bytes differ from its recorded manifest."""
    try:
        observed = _read_json(manifest)
        expected = _runtime_value(
            env_dir,
            str(observed["flash_attn_version"]),
            str(observed["gpu_arch"]),
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        _report_validation(valid=False, detail=str(error))
        return
    valid, detail = _validate(expected, manifest)
    _report_validation(valid=valid, detail=detail)


@app.command("write-pin")
def write_pin(  # noqa: PLR0913 - CLI exposes each provenance artifact explicitly
    source: Path,
    staged: Path,
    candidate: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
) -> None:
    """Record a pinned-vocabulary cache after all artifacts are complete."""
    value = _pin_value(source, staged, candidate, runtime, runner)
    _write_json_atomic(manifest, value)
    typer.echo(f"wrote {manifest}: {value['cache_key']}")


@app.command("validate-pin")
def validate_pin(  # noqa: PLR0913 - CLI exposes each provenance artifact explicitly
    source: Path,
    staged: Path,
    candidate: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
) -> None:
    """Accept a pin cache only when every input and artifact hash matches."""
    try:
        expected = _pin_value(source, staged, candidate, runtime, runner)
    except (OSError, KeyError, ValueError) as error:
        _report_validation(valid=False, detail=str(error))
        return
    valid, detail = _validate(expected, manifest)
    _report_validation(valid=valid, detail=detail)


@app.command("write-output")
def write_output(  # noqa: PLR0913 - CLI exposes each provenance artifact explicitly
    source: Path,
    output: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
    candidate: Path | None = typer.Option(None),
    pin_manifest: Path | None = typer.Option(None),
) -> None:
    """Record a complete single-species or per-chunk prediction CSV."""
    value = _output_value(source, output, runtime, runner, candidate, pin_manifest)
    _write_json_atomic(manifest, value)
    typer.echo(f"wrote {manifest}: {value['cache_key']}")


@app.command("validate-output")
def validate_output(  # noqa: PLR0913 - CLI exposes each provenance artifact explicitly
    source: Path,
    output: Path,
    runtime: Path,
    runner: Path,
    manifest: Path,
    candidate: Path | None = typer.Option(None),
    pin_manifest: Path | None = typer.Option(None),
) -> None:
    """Accept an output only when its rows, bytes, inputs, and runtime match."""
    try:
        expected = _output_value(source, output, runtime, runner, candidate, pin_manifest)
    except (OSError, KeyError, ValueError) as error:
        _report_validation(valid=False, detail=str(error))
        return
    valid, detail = _validate(expected, manifest)
    _report_validation(valid=valid, detail=detail)


if __name__ == "__main__":
    app()
