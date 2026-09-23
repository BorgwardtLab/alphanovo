from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmark import parallel_bootstrap
from experiments.benchmark.parallel_bootstrap import SpectrumBootstrapTask
from experiments.benchmark.registry import DatasetCell, ModelSpec


def _cell(tmp_path: Path, key: str) -> DatasetCell:
    return DatasetCell(
        key=key,
        species_set="test",
        hdf_dir=tmp_path / "hdf",
        mgf_dir=tmp_path / "mgf",
    )


def _model(name: str) -> ModelSpec:
    return ModelSpec(
        name=name,
        kind="competitor",
        tier=1,
        output_format="csv",
        score_sub=None,
        env=None,
        checkpoint=None,
    )


def _task(
    tmp_path: Path,
    cell_key: str,
    species: str,
    models: tuple[ModelSpec, ...],
) -> SpectrumBootstrapTask:
    return SpectrumBootstrapTask(
        cell=_cell(tmp_path, cell_key),
        species=species,
        models=models,
        root=tmp_path,
        num_replicates=5000,
        seed=42,
        resampling_unit="backbone",
    )


def _install_inline_executor(monkeypatch, pool_sizes: list[int]) -> None:
    class InlineExecutor:
        def __init__(self, max_workers: int):
            pool_sizes.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def map(self, function, tasks):
            return map(function, tasks)

    monkeypatch.setattr(parallel_bootstrap, "ProcessPoolExecutor", InlineExecutor)


def test_tasks_preserve_order_and_forward_bootstrap_inputs(tmp_path: Path, monkeypatch):
    models = (_model("second"), _model("first"))
    tasks = (
        _task(tmp_path, "cell_b", "species_b", models),
        _task(tmp_path, "cell_a", "species_a", models[:1]),
    )
    pool_sizes = []
    cache_calls = []
    bootstrap_calls = []
    summaries = {
        "species_b": pd.DataFrame({"value": [2]}),
        "species_a": pd.DataFrame({"value": [1]}),
    }

    def build_caches(task_models, cell, root, species):
        cache_calls.append((task_models, cell, root, species))
        return [root / "cache" / f"{species}-{model.name}.npz" for model in task_models]

    def bootstrap(caches, output_prefix, **settings):
        bootstrap_calls.append((caches, output_prefix, settings))
        return summaries[output_prefix.parent.name]

    _install_inline_executor(monkeypatch, pool_sizes)
    monkeypatch.setattr(parallel_bootstrap.bootstrap_metrics, "build_registered_cache_group", build_caches)
    monkeypatch.setattr(parallel_bootstrap.bootstrap_metrics, "bootstrap_group", bootstrap)

    results = parallel_bootstrap.run_spectrum_bootstrap_tasks(tasks, workers=1)

    assert pool_sizes == [1]
    assert [(result.cell_key, result.species) for result in results] == [
        ("cell_b", "species_b"),
        ("cell_a", "species_a"),
    ]
    assert [call[:2] for call in cache_calls] == [(models, tasks[0].cell), (models[:1], tasks[1].cell)]
    assert [call[2:] for call in cache_calls] == [
        (tmp_path, "species_b"),
        (tmp_path, "species_a"),
    ]
    expected_b_caches = [
        tmp_path / "cache/species_b-second.npz",
        tmp_path / "cache/species_b-first.npz",
    ]
    expected_a_caches = [tmp_path / "cache/species_a-second.npz"]
    assert bootstrap_calls == [
        (
            expected_b_caches,
            tmp_path / "bootstrap/results/spectrum/cell_b/species_b/bootstrap",
            {"num_replicates": 5000, "seed": 42, "resampling_unit": "backbone"},
        ),
        (
            expected_a_caches,
            tmp_path / "bootstrap/results/spectrum/cell_a/species_a/bootstrap",
            {"num_replicates": 5000, "seed": 42, "resampling_unit": "backbone"},
        ),
    ]
    assert results[0].model_caches == (("second", expected_b_caches[0]), ("first", expected_b_caches[1]))
    assert results[1].model_caches == (("second", expected_a_caches[0]),)
    assert results[0].summary is summaries["species_b"]
    assert results[1].summary is summaries["species_a"]


def test_duplicate_task_keys_are_rejected_before_executor_starts(tmp_path: Path, monkeypatch):
    model = _model("model")
    tasks = (
        _task(tmp_path, "cell", "species", (model,)),
        _task(tmp_path / "other", "cell", "species", (model,)),
    )

    class ForbiddenExecutor:
        def __init__(self, **_kwargs):
            raise AssertionError("executor started before task validation")

    monkeypatch.setattr(parallel_bootstrap, "ProcessPoolExecutor", ForbiddenExecutor)

    with pytest.raises(ValueError, match="duplicate spectrum bootstrap task key"):
        parallel_bootstrap.run_spectrum_bootstrap_tasks(tasks, workers=2)


def test_colliding_output_prefixes_are_rejected_before_executor_starts(tmp_path: Path, monkeypatch):
    model = _model("model")
    tasks = (
        _task(tmp_path, "cell", "species", (model,)),
        _task(tmp_path, "cell/.", "species", (model,)),
    )

    class ForbiddenExecutor:
        def __init__(self, **_kwargs):
            raise AssertionError("executor started before output validation")

    monkeypatch.setattr(parallel_bootstrap, "ProcessPoolExecutor", ForbiddenExecutor)

    with pytest.raises(ValueError, match="output prefixes are not disjoint"):
        parallel_bootstrap.run_spectrum_bootstrap_tasks(tasks, workers=2)


def test_empty_tasks_return_without_starting_an_executor(monkeypatch):
    class ForbiddenExecutor:
        def __init__(self, **_kwargs):
            raise AssertionError("executor started for empty input")

    monkeypatch.setattr(parallel_bootstrap, "ProcessPoolExecutor", ForbiddenExecutor)

    assert parallel_bootstrap.run_spectrum_bootstrap_tasks([], workers=3) == []


def test_invalid_worker_count_is_rejected_even_for_empty_input():
    with pytest.raises(ValueError, match="workers must be at least one"):
        parallel_bootstrap.run_spectrum_bootstrap_tasks([], workers=0)


def test_worker_errors_propagate_to_the_caller(tmp_path: Path, monkeypatch):
    task = _task(tmp_path, "cell", "species", (_model("model"),))
    pool_sizes = []

    def build_caches(task_models, _cell, root, species):
        return [root / "cache" / f"{species}-{model.name}.npz" for model in task_models]

    def fail_bootstrap(*_args, **_kwargs):
        raise RuntimeError("bootstrap failed")

    _install_inline_executor(monkeypatch, pool_sizes)
    monkeypatch.setattr(parallel_bootstrap.bootstrap_metrics, "build_registered_cache_group", build_caches)
    monkeypatch.setattr(parallel_bootstrap.bootstrap_metrics, "bootstrap_group", fail_bootstrap)

    with pytest.raises(RuntimeError, match="bootstrap failed"):
        parallel_bootstrap.run_spectrum_bootstrap_tasks([task], workers=4)

    assert pool_sizes == [1]
