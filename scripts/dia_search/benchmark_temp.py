#!/usr/bin/env python3
"""Benchmark persistent and node-local DIA-NN temporary storage."""

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from os import link
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

import typer
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from alphanovo.cli.dia_compare import assert_exact_table
from alphanovo.cli.dia_search import (
    build_diann_command,
    diann_environment,
    read_dia_files,
    validate_dotnet_runtime,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PERCENTILES = (0.25, 0.50, 0.75)
ARM_ORDERS = (
    ("persistent", "scratch"),
    ("scratch", "persistent"),
    ("persistent", "scratch"),
)
app = typer.Typer(no_args_is_help=True)


@dataclass(frozen=True, slots=True)
class _RunOptions:
    dataset: str
    artifact_root: Path
    persistent_root: Path
    scratch_root: Path
    minimum_free_gb: float
    output: Path
    dotnet_root: Path | None = None


@dataclass(frozen=True, slots=True)
class _BenchmarkInputs:
    options: _RunOptions
    raw_files: list[Path]
    fasta: Path
    library: Path
    diann: Path


@dataclass(frozen=True, slots=True)
class _Invocation:
    persistent: Path
    scratch: Path


@dataclass(frozen=True, slots=True)
class _ArmContext:
    dataset: str
    raw_file: Path
    artifact_root: Path
    dotnet_root: Path | None = None


@dataclass(frozen=True, slots=True)
class _CommandExecution:
    """Child-specific process resource measurements.

    Parameters
    ----------
    peak_rss_kb : int
        Peak resident set size for this child process in KiB, matching Linux
        ``wait4``/``rusage.ru_maxrss`` semantics.
    """

    peak_rss_kb: int


def select_percentile_files(files: list[Path]) -> list[Path]:
    """Select files nearest the size quartiles.

    Parameters
    ----------
    files : list[pathlib.Path]
        Candidate input files.

    Returns
    -------
    list[pathlib.Path]
        Files nearest the 25th, 50th, and 75th size percentiles.

    Raises
    ------
    ValueError
        If fewer than three distinct inputs are provided.
    """
    distinct_files = list(dict.fromkeys(files))
    if len(distinct_files) < 3:
        raise ValueError("The benchmark requires at least three distinct inputs.")
    ordered = sorted(distinct_files, key=lambda path: (path.stat().st_size, str(path)))
    return [ordered[round((len(ordered) - 1) * percentile)] for percentile in PERCENTILES]


def paired_improvements(records: list[dict[str, object]]) -> list[float]:
    """Compute paired scratch wall-time improvements.

    Parameters
    ----------
    records : list[dict[str, object]]
        Benchmark arm records containing exact input paths, arms, and elapsed
        seconds.

    Returns
    -------
    list[float]
        ``(persistent - scratch) / persistent`` for each input, in first-seen
        input order.

    Raises
    ------
    ValueError
        If an input has a missing or duplicate arm, an unknown arm, or a
        non-positive persistent duration.
    """
    pairs: dict[object, dict[str, dict[str, object]]] = {}
    for record in records:
        input_path = record["input"]
        arm = str(record["arm"])
        if arm not in {"persistent", "scratch"}:
            raise ValueError(f"Unknown benchmark arm for {input_path}: {arm}")
        pair = pairs.setdefault(input_path, {})
        if arm in pair:
            raise ValueError(f"Duplicate {arm} benchmark arm for {input_path}")
        pair[arm] = record

    improvements = []
    for input_path, pair in pairs.items():
        if set(pair) != {"persistent", "scratch"}:
            raise ValueError(f"Input requires both persistent and scratch benchmark arms: {input_path}")
        persistent = float(pair["persistent"]["elapsed_seconds"])
        if persistent <= 0:
            raise ValueError(f"Persistent elapsed time must be positive for {input_path}")
        scratch = float(pair["scratch"]["elapsed_seconds"])
        improvements.append((persistent - scratch) / persistent)
    return improvements


def scratch_qualifies(
    records: list[dict[str, object]],
    threshold: float = 0.10,
) -> bool:
    """Decide whether scratch meets the output-equality and speed threshold.

    Parameters
    ----------
    records : list[dict[str, object]]
        Paired benchmark arm records.
    threshold : float
        Minimum median paired wall-time improvement.

    Returns
    -------
    bool
        Whether all outputs are identical and the median improvement meets the
        threshold.
    """
    improvements = paired_improvements(records)
    return (
        bool(improvements)
        and all(record["outputs_identical"] is True for record in records)
        and (statistics.median(improvements) >= threshold)
    )


def _compose_config(dataset: str, output_dir: Path, dotnet_root: Path | None = None) -> DictConfig:
    overrides = [
        f"dia_search/dataset={dataset}",
        f"paths.output_dir={output_dir}",
    ]
    if dotnet_root is not None:
        overrides.append(f"tools.dotnet_root={dotnet_root}")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY_ROOT / "config")):
        return compose(
            config_name="dia_search",
            overrides=overrides,
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_provenance() -> dict[str, object]:
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("git executable was not found.")
    commit = subprocess.run(  # noqa: S603
        [git, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPOSITORY_ROOT,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(  # noqa: S603
            [git, "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            cwd=REPOSITORY_ROOT,
        ).stdout
    )
    return {"commit": commit, "dirty": dirty}


def _disk_usage(path: Path) -> dict[str, int]:
    usage = shutil.disk_usage(path)
    return {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def _recursive_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _wait4_retry(pid: int) -> tuple[int, int, object]:
    while True:
        try:
            return os.wait4(pid, 0)
        except InterruptedError:
            continue


def _reap_process(process: subprocess.Popen) -> object:
    waited_pid, status, usage = _wait4_retry(process.pid)
    process.returncode = os.waitstatus_to_exitcode(status)
    if waited_pid != process.pid:
        raise RuntimeError(f"wait4 returned unexpected child PID {waited_pid}; expected {process.pid}")
    return usage


def _execute_command(
    command: list[str],
    environment: dict[str, str],
) -> _CommandExecution:
    """Run one child and return its Linux-specific peak RSS.

    Parameters
    ----------
    command : list[str]
        Executable and arguments.
    environment : dict[str, str]
        Complete child process environment.

    Returns
    -------
    _CommandExecution
        Child-specific peak RSS. Linux reports ``ru_maxrss`` in KiB.

    Raises
    ------
    subprocess.CalledProcessError
        If the child exits with a nonzero status.
    RuntimeError
        If ``wait4`` returns a different child process identifier.
    """
    process = subprocess.Popen(command, env=environment)  # noqa: S603
    try:
        usage = _reap_process(process)
    except BaseException as error:  # noqa: BLE001
        with suppress(ProcessLookupError):
            process.kill()
        try:
            _reap_process(process)
        finally:
            raise error.with_traceback(error.__traceback__)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    return _CommandExecution(peak_rss_kb=int(usage.ru_maxrss))


def _write_json(output: Path, report: dict[str, object]) -> None:
    if output.exists():
        raise FileExistsError(f"Benchmark output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            f"{json.dumps(report, allow_nan=False, indent=2, sort_keys=True)}\n",
            encoding="utf-8",
        )
        try:
            link(temporary, output)
        except FileExistsError as error:
            raise FileExistsError(f"Benchmark output already exists: {output}") from error
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_arm_output(output_dir: Path, artifact_root: Path) -> None:
    output_dir.mkdir(parents=True)
    for name in ("extended.fasta", "speclib.tsv"):
        source = artifact_root / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing benchmark artifact: {source}")
        (output_dir / name).symlink_to(source.resolve(strict=True))


def _prepare_search_directory(command: list[str]) -> Path:
    report_path = Path(command[command.index("--out") + 1]).with_suffix(".parquet")
    search_dir = report_path.parent
    try:
        search_dir.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"DIA-NN search directory already exists: {search_dir}") from error
    return report_path


def _run_arm(
    *,
    context: _ArmContext,
    arm: str,
    output_dir: Path,
    temp_dir: Path,
) -> dict[str, object]:
    _prepare_arm_output(output_dir, context.artifact_root)
    temp_dir.mkdir(parents=True)
    config = _compose_config(context.dataset, output_dir, context.dotnet_root)
    command = build_diann_command(config, [context.raw_file], temp_dir)
    report_path = _prepare_search_directory(command)
    disk_before = _disk_usage(temp_dir)
    started = time.monotonic()
    execution = _execute_command(command, diann_environment(config))
    elapsed_seconds = time.monotonic() - started
    return {
        "input": str(context.raw_file),
        "arm": arm,
        "elapsed_seconds": elapsed_seconds,
        "peak_rss_kb": execution.peak_rss_kb,
        "temp_bytes_written": _recursive_bytes(temp_dir),
        "temp_disk_before": disk_before,
        "temp_disk_after": _disk_usage(temp_dir),
        "temp_dir": str(temp_dir),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "command": command,
        "outputs_identical": None,
    }


def _validate_inputs(options: _RunOptions) -> _BenchmarkInputs:
    initial_config = _compose_config(options.dataset, options.artifact_root, options.dotnet_root)
    raw_files = select_percentile_files(read_dia_files(initial_config))
    for raw_file in raw_files:
        if not raw_file.is_file():
            raise FileNotFoundError(f"Missing DIA input: {raw_file}")

    fasta = options.artifact_root / "extended.fasta"
    library = options.artifact_root / "speclib.tsv"
    diann = Path(initial_config.tools.diann_exe)
    for artifact in (fasta, library, diann):
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing benchmark input: {artifact}")
    validate_dotnet_runtime(initial_config)
    return _BenchmarkInputs(
        options=options,
        raw_files=raw_files,
        fasta=fasta,
        library=library,
        diann=diann,
    )


def _create_invocation(options: _RunOptions) -> _Invocation:
    invocation_name = f"dia-temp-benchmark-{uuid4().hex}"
    invocation = _Invocation(
        persistent=options.persistent_root / invocation_name,
        scratch=options.scratch_root / invocation_name,
    )
    invocation.persistent.mkdir(parents=True)
    invocation.scratch.mkdir()
    return invocation


def _compare_pair(pair_records: list[dict[str, object]]) -> None:
    by_arm = {str(record["arm"]): record for record in pair_records}
    try:
        assert_exact_table(
            Path(str(by_arm["persistent"]["report"])),
            Path(str(by_arm["scratch"]["report"])),
        )
    except AssertionError:
        outputs_identical = False
    else:
        outputs_identical = True
    for record in pair_records:
        record["outputs_identical"] = outputs_identical


def _execute_pairs(inputs: _BenchmarkInputs, invocation: _Invocation) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for index, (raw_file, arm_order) in enumerate(zip(inputs.raw_files, ARM_ORDERS, strict=True)):
        pair_records = []
        context = _ArmContext(
            dataset=inputs.options.dataset,
            raw_file=raw_file,
            artifact_root=inputs.options.artifact_root,
            dotnet_root=inputs.options.dotnet_root,
        )
        for arm in arm_order:
            label = f"{index}-{raw_file.stem}-{arm}"
            output_dir = invocation.persistent / "outputs" / label
            temp_root = invocation.persistent / "temp" if arm == "persistent" else invocation.scratch
            pair_records.append(
                _run_arm(
                    context=context,
                    arm=arm,
                    output_dir=output_dir,
                    temp_dir=temp_root / label,
                )
            )
        _compare_pair(pair_records)
        records.extend(pair_records)
    return records


def _decision(records: list[dict[str, object]]) -> dict[str, object]:
    improvements = paired_improvements(records)
    return {
        "threshold": 0.10,
        "paired_improvements": improvements,
        "median_paired_improvement": statistics.median(improvements),
        "all_outputs_identical": all(record["outputs_identical"] is True for record in records),
        "qualifies": scratch_qualifies(records),
    }


def _capture_provenance(inputs: _BenchmarkInputs) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "git": MappingProxyType(_git_provenance()),
            "input_sha256": MappingProxyType({str(path): _sha256(path) for path in inputs.raw_files}),
            "sha256": MappingProxyType(
                {
                    "diann": _sha256(inputs.diann),
                    "fasta": _sha256(inputs.fasta),
                    "library": _sha256(inputs.library),
                }
            ),
        }
    )


def _build_report(
    inputs: _BenchmarkInputs,
    records: list[dict[str, object]],
    provenance: Mapping[str, object],
) -> dict[str, object]:
    options = inputs.options
    return {
        "dataset": options.dataset,
        "artifact_root": str(options.artifact_root),
        "persistent_root": str(options.persistent_root),
        "scratch_root": str(options.scratch_root),
        "minimum_free_gb": options.minimum_free_gb,
        "selected_inputs": [str(path) for path in inputs.raw_files],
        "input_sha256": dict(provenance["input_sha256"]),
        "sha256": dict(provenance["sha256"]),
        "git": dict(provenance["git"]),
        "records": records,
        "decision": _decision(records),
    }


def _run_benchmark(options: _RunOptions) -> None:
    if options.output.exists():
        raise FileExistsError(f"Benchmark output already exists: {options.output}")
    if shutil.disk_usage(options.scratch_root).free < options.minimum_free_gb * 1024**3:
        raise RuntimeError(f"Insufficient scratch capacity in {options.scratch_root}")

    inputs = _validate_inputs(options)
    provenance = _capture_provenance(inputs)
    invocation = _create_invocation(options)
    try:
        records = _execute_pairs(inputs, invocation)
        _write_json(options.output, _build_report(inputs, records, provenance))
    finally:
        shutil.rmtree(invocation.scratch)


@app.command()
def run(  # noqa: PLR0913
    dataset: str = typer.Option(...),
    artifact_root: Path = typer.Option(...),
    persistent_root: Path = typer.Option(...),
    scratch_root: Path = typer.Option(...),
    minimum_free_gb: float = typer.Option(...),
    output: Path = typer.Option(...),
    dotnet_root: Path | None = typer.Option(None),
) -> None:
    """Run the paired DIA-NN temporary-storage benchmark."""
    _run_benchmark(
        _RunOptions(
            dataset=dataset,
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=minimum_free_gb,
            output=output,
            dotnet_root=dotnet_root,
        )
    )


@app.command()
def decide(
    input_path: Path = typer.Option(..., "--input"),
) -> None:
    """Print the benchmark qualification decision as JSON."""
    report = json.loads(input_path.read_text(encoding="utf-8"))
    records = report["records"]
    typer.echo(json.dumps(_decision(records), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
