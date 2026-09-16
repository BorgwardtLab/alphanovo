"""Run packed, content-validated RNoVA stage-five inference."""

import csv
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer

from experiments.benchmark.rnova_cache import (
    _output_value,
    _pin_value,
    _validate,
    _write_json_atomic,
)
from experiments.benchmark.rnova_chunk import split_mgf

app = typer.Typer(add_completion=False, help="Run packed RNoVA stage-five inference.")
CSV_HEADER = ["title", "sequence", "score"]


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _mgf_scans(path: Path) -> list[str]:  # noqa: C901 - strict stateful MGF parsing
    scans: list[str] = []
    current_scan: str | None = None
    in_spectrum = False
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            field = line.strip()
            if field == "BEGIN IONS":
                if in_spectrum:
                    raise ValueError(f"nested BEGIN IONS in {path} at line {line_number}")
                in_spectrum = True
                current_scan = None
            elif field == "END IONS":
                if not in_spectrum:
                    raise ValueError(f"END IONS without BEGIN IONS in {path} at line {line_number}")
                if current_scan is None:
                    raise ValueError(f"spectrum missing SCANS in {path} at line {line_number}")
                scans.append(current_scan)
                in_spectrum = False
            elif in_spectrum and field.startswith("SCANS="):
                if current_scan is not None:
                    raise ValueError(f"spectrum has duplicate SCANS in {path} at line {line_number}")
                current_scan = field.removeprefix("SCANS=").strip()
                if not current_scan:
                    raise ValueError(f"spectrum has empty SCANS in {path} at line {line_number}")
    if in_spectrum:
        raise ValueError(f"unterminated spectrum in {path}")
    if not scans:
        raise ValueError(f"no spectra with SCANS found in {path}")
    return scans


def _read_native_csv(path: Path, expected_scans: list[str]) -> list[list[str]]:
    try:
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader)
            rows = list(reader)
    except StopIteration:
        raise ValueError(f"native output is empty: {path}") from None
    except csv.Error as error:
        raise ValueError(f"malformed native CSV: {path}: {error}") from error
    if header != CSV_HEADER:
        raise ValueError(f"native output header must be {CSV_HEADER}: {path}")
    if any(len(row) != 3 for row in rows):
        raise ValueError(f"native output rows must contain exactly three fields: {path}")
    titles = [row[0] for row in rows]
    if titles != expected_scans:
        raise ValueError(f"native output titles do not match staged SCANS order: {path}")
    return rows


def _manifest_path(output: Path) -> Path:
    return Path(f"{output}.manifest.json")


def _cached_child_is_valid(  # noqa: PLR0913 - cache identity has explicit artifacts
    chunk: Path,
    output: Path,
    expected_scans: list[str],
    runtime_manifest: Path,
    native_runner: Path,
    candidate: Path,
    pin_manifest: Path,
) -> bool:
    manifest = _manifest_path(output)
    if not output.is_file() or not manifest.is_file():
        return False
    try:
        expected = _output_value(
            chunk,
            output,
            runtime_manifest,
            native_runner,
            candidate,
            pin_manifest,
        )
        valid, _ = _validate(expected, manifest)
        if not valid:
            return False
        _read_native_csv(output, expected_scans)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def _run_chunk(  # noqa: PLR0913 - every provenance/execution path is explicit
    chunk: Path,
    expected_scans: list[str],
    runtime_manifest: Path,
    native_runner: Path,
    pixi: Path,
    pixi_manifest: Path,
    candidate: Path,
    pin_manifest: Path,
) -> Path:
    output = chunk.with_suffix(".csv")
    log = chunk.with_suffix(".log")
    if _cached_child_is_valid(
        chunk,
        output,
        expected_scans,
        runtime_manifest,
        native_runner,
        candidate,
        pin_manifest,
    ):
        with log.open("a") as handle:
            handle.write("reused validated cached output\n")
        return output

    command = [
        str(pixi),
        "run",
        "--frozen",
        "--no-install",
        "--manifest-path",
        str(pixi_manifest),
        "-e",
        "rnova",
        "bash",
        str(native_runner),
        "seqfill",
        str(chunk),
        str(output),
        str(candidate),
    ]
    with log.open("w") as handle:
        result = subprocess.run(  # noqa: S603 - all argv fields are explicit local artifacts
            command,
            check=False,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode != 0:
        raise RuntimeError(f"native stage five failed for {chunk}; see {log}")

    expected = _output_value(
        chunk,
        output,
        runtime_manifest,
        native_runner,
        candidate,
        pin_manifest,
    )
    valid, detail = _validate(expected, _manifest_path(output))
    if not valid:
        raise ValueError(f"invalid native output manifest: {detail}")
    _read_native_csv(output, expected_scans)
    return output


def _validate_existing_final(  # noqa: PLR0913 - final identity has explicit artifacts
    output: Path,
    expected_scans: list[str],
    staged: Path,
    runtime_manifest: Path,
    candidate: Path,
    pin_manifest: Path,
) -> None:
    manifest = _manifest_path(output)
    if not output.exists() and not manifest.exists():
        return
    if not output.is_file() or not manifest.is_file():
        raise ValueError(f"existing final artifact pair is incomplete: {output}")
    try:
        _read_native_csv(output, expected_scans)
        expected = _output_value(
            staged,
            output,
            runtime_manifest,
            Path(__file__),
            candidate,
            pin_manifest,
        )
        valid, detail = _validate(expected, manifest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"existing final artifact is invalid: {error}") from error
    if not valid:
        raise ValueError(f"existing final artifact is invalid: {detail}")


def _require_unchanged_pin(  # noqa: PLR0913 - pin identity has explicit artifacts
    source: Path,
    staged: Path,
    candidate: Path,
    runtime_manifest: Path,
    native_runner: Path,
    pin_manifest: Path,
    original_pin: dict[str, object],
) -> None:
    try:
        current_pin = _pin_value(source, staged, candidate, runtime_manifest, native_runner)
        manifest_valid, detail = _validate(original_pin, pin_manifest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"pin changed during packed execution: {error}") from error
    if current_pin != original_pin or not manifest_valid:
        raise ValueError(f"pin changed during packed execution: {detail}")


def _publish_final(  # noqa: PLR0913 - final identity has explicit artifacts
    output: Path,
    rows: list[list[str]],
    expected_scans: list[str],
    source: Path,
    staged: Path,
    runtime_manifest: Path,
    native_runner: Path,
    candidate: Path,
    pin_manifest: Path,
    original_pin: dict[str, object],
) -> None:
    csv_descriptor, csv_temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".partial", dir=output.parent
    )
    csv_temporary = Path(csv_temporary_name)
    manifest = _manifest_path(output)
    manifest_temporary = output.parent / f".{manifest.name}.{os.getpid()}.partial"
    try:
        with os.fdopen(csv_descriptor, "w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(CSV_HEADER)
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        _read_native_csv(csv_temporary, expected_scans)
        value = _output_value(
            staged,
            csv_temporary,
            runtime_manifest,
            Path(__file__),
            candidate,
            pin_manifest,
        )
        _require_unchanged_pin(
            source,
            staged,
            candidate,
            runtime_manifest,
            native_runner,
            pin_manifest,
            original_pin,
        )
        _write_json_atomic(manifest_temporary, value)
        os.replace(manifest_temporary, manifest)
        try:
            os.replace(csv_temporary, output)
        except BaseException:
            manifest.unlink(missing_ok=True)
            raise
    except BaseException:
        csv_temporary.unlink(missing_ok=True)
        manifest_temporary.unlink(missing_ok=True)
        raise


@app.command("run")
def run_packed(  # noqa: C901, PLR0912, PLR0913 - CLI keeps explicit provenance paths
    source: Path,
    pin_dir: Path,
    runtime_manifest: Path,
    native_runner: Path,
    pixi: Path,
    pixi_manifest: Path,
    output_dir: Path,
    workers: int,
    chunk_size: int,
) -> Path:
    """Run packed RNoVA stage-five inference.

    Parameters
    ----------
    source : pathlib.Path
        Original MGF used to create the native pin.
    pin_dir : pathlib.Path
        Completed native pin directory.
    runtime_manifest : pathlib.Path
        Pinned native runtime manifest.
    native_runner : pathlib.Path
        Frozen native pin/SeqFiller runner.
    pixi : pathlib.Path
        Pixi executable.
    pixi_manifest : pathlib.Path
        Pixi workspace manifest containing the RNoVA environment.
    output_dir : pathlib.Path
        Directory receiving chunks, logs, and final predictions.
    workers : int
        Maximum concurrent native stage-five processes.
    chunk_size : int
        Maximum spectra per stage-five chunk.

    Returns
    -------
    pathlib.Path
        Final predictions CSV.
    """
    if workers <= 0:
        raise ValueError(f"workers must be positive, got {workers}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    artifacts = (
        (source, "source"),
        (runtime_manifest, "runtime manifest"),
        (native_runner, "native runner"),
        (pixi, "pixi"),
        (pixi_manifest, "pixi manifest"),
    )
    for path, label in artifacts:
        _require_file(path, label)

    staged = pin_dir / "staged.mgf"
    candidate = pin_dir / "candidate.txt"
    pin_manifest = pin_dir / "manifest.json"
    for path, label in (
        (staged, "pinned staged MGF"),
        (candidate, "pinned candidate vocabulary"),
        (pin_manifest, "pin manifest"),
    ):
        _require_file(path, label)

    try:
        expected_pin = _pin_value(source, staged, candidate, runtime_manifest, native_runner)
        pin_valid, pin_detail = _validate(expected_pin, pin_manifest)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid pin: {error}") from error
    if not pin_valid:
        raise ValueError(f"invalid pin: {pin_detail}")

    expected_scans = _mgf_scans(staged)
    output = output_dir / "predictions.csv"
    _validate_existing_final(
        output,
        expected_scans,
        staged,
        runtime_manifest,
        candidate,
        pin_manifest,
    )
    if output.is_file():
        return output

    chunks = split_mgf(staged, output_dir / "chunks", chunk_size)
    chunk_scans = [_mgf_scans(chunk) for chunk in chunks]
    if [scan for scans in chunk_scans for scan in scans] != expected_scans:
        raise ValueError("chunk SCANS order does not match staged MGF")

    executor = ThreadPoolExecutor(max_workers=workers)
    futures = []
    try:
        futures = [
            executor.submit(
                _run_chunk,
                chunk,
                scans,
                runtime_manifest,
                native_runner,
                pixi,
                pixi_manifest,
                candidate,
                pin_manifest,
            )
            for chunk, scans in zip(chunks, chunk_scans, strict=True)
        ]
        for future in as_completed(futures):
            future.result()
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    rows: list[list[str]] = []
    for chunk, scans in zip(chunks, chunk_scans, strict=True):
        child = chunk.with_suffix(".csv")
        if not _cached_child_is_valid(
            chunk,
            child,
            scans,
            runtime_manifest,
            native_runner,
            candidate,
            pin_manifest,
        ):
            raise ValueError(f"native child failed final manifest validation: {child}")
        rows.extend(_read_native_csv(child, scans))

    output_dir.mkdir(parents=True, exist_ok=True)
    _publish_final(
        output,
        rows,
        expected_scans,
        source,
        staged,
        runtime_manifest,
        native_runner,
        candidate,
        pin_manifest,
        expected_pin,
    )
    return output


if __name__ == "__main__":
    app()
