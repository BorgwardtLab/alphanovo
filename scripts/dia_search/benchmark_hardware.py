#!/usr/bin/env python3
"""Benchmark DIA-NN CPU allocations for the HumanP1 search stage.

Each arm is one DIA-NN invocation over the same DIA files at a different core count,
mirroring production, where the spectral library load and FASTA digest are amortized
across every file in a single search job. One arm per SLURM job: the allocation is
fixed at submission, so arms cannot be looped inside one process.
"""

import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import typer
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from alphanovo.cli.dia_compare import assert_exact_table
from alphanovo.cli.dia_search import (
    build_diann_command,
    diann_environment,
    diann_threads,
    read_dia_files,
    validate_dotnet_runtime,
)

# benchmark_temp's process reaping and provenance capture were validated against a
# completed run; reuse rather than fork them.
from scripts.dia_search.benchmark_temp import (
    _git_provenance,
    _prepare_arm_output,
    _prepare_search_directory,
    _reap_process,
    _recursive_bytes,
    _sha256,
    _write_json,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WITHIN_FASTEST = 0.10
app = typer.Typer(no_args_is_help=True)


@dataclass(frozen=True, slots=True)
class _Execution:
    peak_rss_kb: int
    user_seconds: float
    system_seconds: float


def select_spread_files(files: list[Path], count: int) -> list[Path]:
    """Select files evenly spread across the size distribution.

    Parameters
    ----------
    files : list[pathlib.Path]
        Candidate inputs.
    count : int
        Number of files to select.

    Returns
    -------
    list[pathlib.Path]
        Deterministic size-spread selection, ordered by size.

    Raises
    ------
    ValueError
        If fewer distinct inputs are available than requested.
    """
    distinct = list(dict.fromkeys(files))
    if len(distinct) < count:
        raise ValueError(f"Requested {count} files but only {len(distinct)} distinct inputs are available.")
    ordered = sorted(distinct, key=lambda path: (path.stat().st_size, str(path)))
    if count == 1:
        return [ordered[len(ordered) // 2]]
    step = (len(ordered) - 1) / (count - 1)
    return [ordered[round(index * step)] for index in range(count)]


def assert_allocation_matches(cores: int) -> None:
    """Fail when the arm label disagrees with the allocation SLURM granted.

    The arm is defined by ``--cpus-per-task`` at submission, while ``--cores`` only
    labels the record. A mismatch would silently attribute one allocation's timings to
    another arm, so it must abort before DIA-NN burns hours.

    Parameters
    ----------
    cores : int
        Physical cores the arm claims.

    Raises
    ------
    RuntimeError
        If the running job was allocated a different number of cores.
    """
    requested = os.environ.get("SLURM_CPUS_PER_TASK")
    if requested is not None and int(requested) != cores:
        raise RuntimeError(f"Arm claims {cores} cores but SLURM allocated {requested}.")


def _compose_config(
    dataset: str,
    output_dir: Path,
    cores: int,
    dotnet_root: Path | None,
) -> DictConfig:
    overrides = [
        f"dia_search/dataset={dataset}",
        f"paths.output_dir={output_dir}",
        f"workflow.stages.search.launcher.cpus_per_task={cores}",
    ]
    if dotnet_root is not None:
        overrides.append(f"tools.dotnet_root={dotnet_root}")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY_ROOT / "config")):
        return compose(config_name="dia_search", overrides=overrides)


def _execute_command(command: list[str], environment: dict[str, str]) -> _Execution:
    process = subprocess.Popen(command, env=environment)  # noqa: S603
    try:
        usage = _reap_process(process)
    except BaseException as error:  # noqa: BLE001
        process.kill()
        try:
            _reap_process(process)
        finally:
            raise error.with_traceback(error.__traceback__)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    # wait4 reports this child's own resource usage, so it needs no baseline. Subtracting
    # the cumulative RUSAGE_CHILDREN total would remove the dotnet probe's CPU time from
    # the search and understate cpu_core_seconds.
    return _Execution(
        peak_rss_kb=int(usage.ru_maxrss),
        user_seconds=usage.ru_utime,
        system_seconds=usage.ru_stime,
    )


def cpu_efficiency(core_seconds: float, wall_seconds: float, logical_cpus: int) -> float:
    """Compute the fraction of the allocation the search actually used.

    The denominator is the affinity mask, not the physical core count: ``rusage``
    accumulates CPU time on both hyperthread siblings of a core, so dividing by cores
    reports above 1.0 on a hyperthreaded node and stops being a fraction.

    Parameters
    ----------
    core_seconds : float
        Summed user and system CPU time.
    wall_seconds : float
        Elapsed wall time.
    logical_cpus : int
        Hardware threads SLURM allocated.

    Returns
    -------
    float
        CPU-seconds consumed over CPU-seconds reserved.

    Example
    -------
    >>> from scripts.dia_search.benchmark_hardware import cpu_efficiency
    >>> cpu_efficiency(core_seconds=6400.0, wall_seconds=100.0, logical_cpus=128)
    0.5
    """
    return core_seconds / (wall_seconds * logical_cpus)


@app.command()
def run(  # noqa: PLR0913
    dataset: str = typer.Option(...),
    artifact_root: Path = typer.Option(...),
    output_root: Path = typer.Option(...),
    cores: int = typer.Option(..., help="Physical cores, matching --cpus-per-task."),
    raw_file_count: int = typer.Option(..., help="Files to search in the single invocation."),
    replicate: int = typer.Option(0),
    output: Path = typer.Option(...),
    dotnet_root: Path | None = typer.Option(None),
) -> None:
    """Run one hardware arm and write its benchmark record."""
    assert_allocation_matches(cores)
    threads = diann_threads()
    arm = f"{cores}c-{threads}t"
    invocation = output_root / f"dia-hardware-{arm}-r{replicate}-{uuid4().hex}"
    search_output = invocation / "outputs"
    probe = _compose_config(dataset, search_output, cores, dotnet_root)
    raw_files = select_spread_files(read_dia_files(probe), raw_file_count)
    validate_dotnet_runtime(probe)

    _prepare_arm_output(search_output, artifact_root)
    temp_dir = invocation / "temp"
    temp_dir.mkdir(parents=True)
    config = _compose_config(dataset, search_output, cores, dotnet_root)
    command = build_diann_command(config, raw_files, temp_dir)
    report_path = _prepare_search_directory(command)

    started = time.monotonic()
    execution = _execute_command(command, diann_environment(config))
    elapsed_seconds = time.monotonic() - started

    core_seconds = execution.user_seconds + execution.system_seconds
    _write_json(
        output,
        {
            "arm": arm,
            "dataset": dataset,
            "physical_cores": cores,
            "diann_threads": threads,
            "allocated_logical_cpus": threads,
            "replicate": replicate,
            "raw_files": [str(path) for path in raw_files],
            "raw_file_count": len(raw_files),
            "search_wall_seconds": elapsed_seconds,
            "peak_rss_gib": execution.peak_rss_kb / 1048576,
            "cpu_core_seconds": core_seconds,
            "cpu_efficiency": cpu_efficiency(core_seconds, elapsed_seconds, threads),
            "temp_peak_gib": _recursive_bytes(temp_dir) / 1073741824,
            "completed": 1,
            "report": str(report_path),
            "command": command,
            "nodename": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "git": _git_provenance(),
            "input_sha256": {str(path): _sha256(path) for path in raw_files},
        },
    )


def _outputs_identical(records: list[dict]) -> int:
    reference = Path(str(records[0]["report"]))
    for record in records[1:]:
        try:
            assert_exact_table(reference, Path(str(record["report"])))
        except AssertionError:
            return 0
    return 1


def _decide(records: list[dict], dataset_file_count: int) -> dict:
    by_arm: dict[str, list[dict]] = {}
    for record in records:
        by_arm.setdefault(str(record["arm"]), []).append(record)
    arms = [
        {
            "arm": arm,
            "physical_cores": entries[0]["physical_cores"],
            "diann_threads": entries[0]["diann_threads"],
            "raw_file_count": entries[0]["raw_file_count"],
            "replicates": len(entries),
            "search_wall_seconds": min(float(entry["search_wall_seconds"]) for entry in entries),
            "peak_rss_gib": max(float(entry["peak_rss_gib"]) for entry in entries),
            "cpu_core_seconds": max(float(entry["cpu_core_seconds"]) for entry in entries),
            "cpu_efficiency": max(float(entry["cpu_efficiency"]) for entry in entries),
            "temp_peak_gib": max(float(entry["temp_peak_gib"]) for entry in entries),
        }
        for arm, entries in by_arm.items()
    ]
    arms.sort(key=lambda entry: entry["physical_cores"])
    fastest = min(arm["search_wall_seconds"] for arm in arms)
    within = [arm for arm in arms if arm["search_wall_seconds"] <= fastest * (1 + WITHIN_FASTEST)]
    chosen = within[0]
    # A subset arm ranks core counts fine, but its peak RSS never reaches the cross-run
    # MBR phase and its wall time omits 236 files of extraction, so sizing production
    # from it would under-request memory and time. Emit those only from a full run.
    sized_from_full_run = all(arm["raw_file_count"] == dataset_file_count for arm in arms)
    return {
        "arms": arms,
        "fastest_wall_seconds": fastest,
        "within_fastest": WITHIN_FASTEST,
        "chosen_arm": chosen["arm"],
        "dataset_file_count": dataset_file_count,
        "sized_from_full_run": sized_from_full_run,
        "production_cpus_per_task": chosen["physical_cores"],
        "production_diann_threads": chosen["diann_threads"],
        "production_mem_gb": -(-chosen["peak_rss_gib"] * 1.25 // 1) if sized_from_full_run else None,
        "production_timeout_min": -(-chosen["search_wall_seconds"] * 1.5 // 60) if sized_from_full_run else None,
    }


@app.command()
def summarize(root: Path = typer.Option(...), dotnet_root: Path | None = typer.Option(None)) -> None:
    """Summarize completed hardware arms and emit the sizing decision."""
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("*.json"))]
    if not records:
        raise FileNotFoundError(f"No benchmark records found under {root}")
    datasets = {str(record["dataset"]) for record in records}
    if len(datasets) != 1:
        raise ValueError(f"Records span multiple datasets and are not comparable: {sorted(datasets)}")
    config = _compose_config(datasets.pop(), root, records[0]["physical_cores"], dotnet_root)
    report = {
        "completed": int(all(record["completed"] == 1 for record in records)),
        "outputs_identical": _outputs_identical(records),
        "record_count": len(records),
        **_decide(records, len(read_dia_files(config))),
    }
    typer.echo(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
