"""Build named benchmark tasks from explicit inputs and inventories."""

import csv
import sys
from pathlib import Path

from omegaconf import DictConfig

from alphanovo.utils.submitit import SlurmCommand


def _manifest(path: str, columns: int, delimiter: str | None = None) -> list[list[str]]:
    lines = Path(path).read_text().splitlines()
    records = [line.split(delimiter) for line in lines]
    if not records or any(len(record) != columns or not all(record) for record in records):
        raise ValueError(f"{path}: expected {columns} fields per task, without blank entries")
    assert all(len(record) == columns for record in records)
    return records


def build_tasks(options: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Expand complete manifests into zero-based Submitit tasks before submission."""
    operation = options.operation
    prefix = [sys.executable, "-m"]
    if operation in {"bootstrap_cache", "export_psm", "rescore", "per_species", "derive_subsets"}:
        if len(args) != 1:
            raise ValueError(f"{operation} requires one manifest path after --")
        widths = {"bootstrap_cache": 3, "export_psm": 2, "rescore": 2, "per_species": 2, "derive_subsets": 1}
        delimiter = "|" if operation == "per_species" else None
        records = _manifest(args[0], widths[operation], delimiter)
        commands = [_record_command(operation, record, options, prefix) for record in records]
    elif operation in {"bootstrap_cache_group", "bootstrap_group"}:
        required = 1 if operation == "bootstrap_cache_group" else 2
        if len(args) != required:
            raise ValueError(f"{operation} requires {required} CSV manifest paths after --")
        with Path(args[0]).open(newline="") as handle:
            records = list(csv.DictReader(handle))
        subcommand = "build-registered-cache-group" if required == 1 else "run-registered-group"
        commands = [
            [*prefix, "experiments.benchmark.bootstrap_metrics", subcommand, *args, str(index), *options.arguments]
            for index in range(len(records))
        ]
        if operation == "bootstrap_cache_group":
            commands = [[*command, "--runtag", options.runtag] for command in commands]
    elif operation in {"rescore_benchmarks", "stage_raw"}:
        module, subcommand = {
            "rescore_benchmarks": ("score_cell", []),
            "stage_raw": ("stage_raw_sources", ["stage"]),
        }[operation]
        commands = [
            [*prefix, f"experiments.benchmark.{module}", *subcommand, item, *options.arguments, *args]
            for item in options["items"]
        ]
    else:
        raise ValueError(f"Unknown benchmark operation: {operation}")
    assert commands, "the workflow inventory must contain tasks"
    return [SlurmCommand(command, cwd, index) for index, command in enumerate(commands)]


def _record_command(operation: str, record: list[str], options: DictConfig, prefix: list[str]) -> list[str]:
    assert record
    assert prefix
    if operation == "bootstrap_cache":
        return [
            *prefix,
            "experiments.benchmark.bootstrap_metrics",
            "build-registered-cache",
            *record,
            "--runtag",
            options.runtag,
        ]
    if operation == "per_species":
        benchmark, hdf = record
        return [
            *prefix,
            "experiments.benchmark.job_steps",
            "species",
            benchmark,
            Path(hdf).stem,
            "--runtag",
            options.runtag,
        ]
    if operation == "derive_subsets":
        return [*prefix, "experiments.benchmark.job_steps", "derive-subsets", record[0], "--suite", options.suite]
    module = "export_psm" if operation == "export_psm" else "job_steps"
    action = [] if operation == "export_psm" else ["score", "--force", "--export"]
    return [*prefix, f"experiments.benchmark.{module}", *action, *record, "--runtag", options.runtag]
