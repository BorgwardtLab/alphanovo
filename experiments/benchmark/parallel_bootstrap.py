"""Process-level orchestration for independent spectrum bootstrap groups."""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from experiments.benchmark import bootstrap_metrics
from experiments.benchmark.registry import DatasetCell, ModelSpec


@dataclass(frozen=True)
class SpectrumBootstrapTask:
    """Describe one independently writable spectrum bootstrap group.

    Parameters
    ----------
    cell : DatasetCell
        Registered dataset cell whose aligned caches are built.
    species : str
        Normalized species name within the dataset cell.
    models : tuple of ModelSpec
        Models to compare, in the order retained by the result.
    root : pathlib.Path
        Benchmark product root.
    num_replicates : int
        Number of paired bootstrap replicates.
    seed : int
        Deterministic bootstrap seed.
    resampling_unit : str
        Sampling unit forwarded to the bootstrap implementation.
    """

    cell: DatasetCell
    species: str
    models: tuple[ModelSpec, ...]
    root: Path
    num_replicates: int
    seed: int
    resampling_unit: str


@dataclass(frozen=True)
class SpectrumBootstrapResult:
    """Return the products of one spectrum bootstrap group.

    Parameters
    ----------
    cell_key : str
        Stable key of the evaluated dataset cell.
    species : str
        Normalized species name within the dataset cell.
    model_caches : tuple[tuple[str, pathlib.Path], ...]
        Model names paired with cache paths in task model order.
    summary : pandas.DataFrame
        Validated summary returned by the bootstrap implementation.
    """

    cell_key: str
    species: str
    model_caches: tuple[tuple[str, Path], ...]
    summary: pd.DataFrame


def _output_prefix(task: SpectrumBootstrapTask) -> Path:
    return task.root / "bootstrap/results/spectrum" / task.cell.key / task.species / "bootstrap"


def _run_spectrum_bootstrap_task(task: SpectrumBootstrapTask) -> SpectrumBootstrapResult:
    cache_paths = bootstrap_metrics.build_registered_cache_group(task.models, task.cell, task.root, task.species)
    model_caches = tuple((model.name, cache_path) for model, cache_path in zip(task.models, cache_paths, strict=True))
    summary = bootstrap_metrics.bootstrap_group(
        cache_paths,
        _output_prefix(task),
        num_replicates=task.num_replicates,
        seed=task.seed,
        resampling_unit=task.resampling_unit,
    )
    return SpectrumBootstrapResult(
        cell_key=task.cell.key,
        species=task.species,
        model_caches=model_caches,
        summary=summary,
    )


def _validate_tasks(tasks: tuple[SpectrumBootstrapTask, ...]) -> None:
    keys: set[tuple[str, str]] = set()
    prefixes: list[Path] = []
    for task in tasks:
        key = (task.cell.key, task.species)
        if key in keys:
            raise ValueError(f"duplicate spectrum bootstrap task key: {key!r}")
        keys.add(key)

        prefix = _output_prefix(task).resolve(strict=False)
        overlaps = any(
            prefix == existing or prefix in existing.parents or existing in prefix.parents for existing in prefixes
        )
        if overlaps:
            raise ValueError(f"spectrum bootstrap output prefixes are not disjoint: {prefix}")
        prefixes.append(prefix)


def run_spectrum_bootstrap_tasks(tasks: Sequence[SpectrumBootstrapTask], workers: int) -> list[SpectrumBootstrapResult]:
    """Run independent spectrum bootstrap groups in bounded worker processes.

    Parameters
    ----------
    tasks : sequence of SpectrumBootstrapTask
        Fully specified groups to execute. Input order determines result order.
    workers : int
        Maximum process count. The executor is additionally bounded by the
        number of tasks.

    Returns
    -------
    list of SpectrumBootstrapResult
        Completed groups in the same order as ``tasks``.

    Raises
    ------
    ValueError
        If ``workers`` is less than one, task keys repeat, or output prefixes
        are not disjoint.
    Exception
        Any exception raised while building caches or bootstrapping a group is
        propagated to the caller.
    """
    if workers < 1:
        raise ValueError("workers must be at least one")
    task_batch = tuple(tasks)
    _validate_tasks(task_batch)
    if not task_batch:
        return []

    with ProcessPoolExecutor(max_workers=min(workers, len(task_batch))) as executor:
        return list(executor.map(_run_spectrum_bootstrap_task, task_batch))
