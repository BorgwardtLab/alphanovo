"""Build named benchmark tasks from explicit inputs and inventories."""

import csv
import sys
from pathlib import Path

from omegaconf import DictConfig

from alphanovo.utils.submitit import SlurmCommand
from experiments.benchmark.audit_tokenization import CELLS, _tasks


def _manifest(path: str, columns: int, delimiter: str | None = None) -> list[list[str]]:
    lines = Path(path).read_text().splitlines()
    records = [line.split(delimiter) for line in lines]
    if not records or any(len(record) != columns or not all(record) for record in records):
        raise ValueError(f"{path}: expected {columns} fields per task, without blank entries")
    assert all(len(record) == columns for record in records)
    return records


def _audit_count(source: str, benchmarks: list[str]) -> int:
    if tuple(benchmarks) != CELLS:
        raise ValueError(f"audit benchmarks must preserve the worker inventory order: {CELLS}")
    count = len(_tasks(Path(source)))
    assert count > 0
    return count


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
    elif operation in {"audit_scoring", "audit_tokenization"}:
        if len(args) != 3:
            raise ValueError(f"{operation} requires two source/result roots and an output root after --")
        inventory = args[1] if operation == "audit_tokenization" else args[0]
        count = _audit_count(inventory, list(options.benchmarks))
        commands = [_audit_command(operation, args, index, cwd) for index in range(count)]
    elif operation in {"rescore_benchmarks", "allowlist", "stage_raw"}:
        module, subcommand = {
            "rescore_benchmarks": ("score_cell", []),
            "allowlist": ("audit_allowlist_impact", []),
            "stage_raw": ("stage_raw_sources", ["stage"]),
        }[operation]
        commands = [
            [*prefix, f"experiments.benchmark.{module}", *subcommand, item, *options.arguments, *args]
            for item in options["items"]
        ]
        if operation == "allowlist":
            commands = [
                [*command, "--out", str(Path(options.output) / f"{item}.json")]
                for item, command in zip(options["items"], commands, strict=True)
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


def _audit_command(operation: str, args: list[str], index: int, cwd: Path) -> list[str]:
    source, baseline, output = args
    assert index >= 0
    assert all((source, baseline, output))
    if operation == "audit_tokenization":
        return [
            sys.executable,
            "-B",
            "-m",
            "experiments.benchmark.audit_tokenization",
            "run-species",
            str(index),
            "--before-root",
            source,
            "--after-root",
            baseline,
            "--output-root",
            output,
        ]
    return [
        sys.executable,
        "-B",
        "-c",
        "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1),run_name='__main__')",
        source,
        str(cwd / "experiments/benchmark/audit_scoring.py"),
        "evaluate-species",
        str(index),
        "--source-root",
        source,
        "--baseline-root",
        baseline,
        "--output-root",
        output,
    ]
