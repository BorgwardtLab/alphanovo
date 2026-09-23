from dataclasses import FrozenInstanceError
from typing import ClassVar

import pytest

from experiments.benchmark import parallel_hla


def _task(name: str, output_prefix: str | None = None) -> parallel_hla.HlaEvaluationTask:
    return parallel_hla.HlaEvaluationTask(
        prediction_dir=f"predictions/{name}",
        reference_path=f"references/{name}.parquet",
        output_prefix=output_prefix or f"evaluations/{name}",
        cohort_path=f"cohorts/{name}.json",
    )


class _InlineExecutor:
    created_with: ClassVar[list[int]] = []

    def __init__(self, max_workers: int):
        self.created_with.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def map(self, function, tasks):
        return map(function, tasks)


def test_hla_evaluation_task_is_frozen():
    task = _task("model")

    with pytest.raises(FrozenInstanceError):
        task.output_prefix = "other"  # type: ignore[misc]


def test_run_hla_evaluations_preserves_order_and_bounds_workers(monkeypatch):
    _InlineExecutor.created_with = []
    tasks = [_task("model-z"), _task("model-a"), _task("model-m")]

    def fake_evaluate_model(*_args, **_kwargs):
        return None

    monkeypatch.setattr(parallel_hla, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(parallel_hla, "evaluate_model", fake_evaluate_model)

    outputs = parallel_hla.run_hla_evaluations(tasks, workers=20)

    assert outputs == [task.output_prefix for task in tasks]
    assert _InlineExecutor.created_with == [3]


def test_run_hla_evaluations_rejects_duplicate_outputs_before_executor(monkeypatch):
    tasks = [_task("first", "evaluations/shared"), _task("second", "evaluations/shared")]

    def unexpected_executor(*_args, **_kwargs):
        raise AssertionError("executor must not be constructed")

    monkeypatch.setattr(parallel_hla, "ProcessPoolExecutor", unexpected_executor)

    with pytest.raises(ValueError, match="output prefixes must be unique"):
        parallel_hla.run_hla_evaluations(tasks, workers=2)


def test_run_hla_evaluations_uses_requested_worker_bound(monkeypatch):
    _InlineExecutor.created_with = []
    monkeypatch.setattr(parallel_hla, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(parallel_hla, "evaluate_model", lambda *_args, **_kwargs: None)

    parallel_hla.run_hla_evaluations([_task("one"), _task("two"), _task("three")], workers=2)

    assert _InlineExecutor.created_with == [2]


def test_run_hla_evaluations_returns_empty_without_executor(monkeypatch):
    def unexpected_executor(*_args, **_kwargs):
        raise AssertionError("executor must not be constructed")

    monkeypatch.setattr(parallel_hla, "ProcessPoolExecutor", unexpected_executor)

    assert parallel_hla.run_hla_evaluations([], workers=4) == []


def test_run_hla_evaluations_rejects_nonpositive_workers():
    with pytest.raises(ValueError, match="workers must be positive"):
        parallel_hla.run_hla_evaluations([], workers=0)


def test_run_hla_evaluations_propagates_evaluation_failure(monkeypatch):
    _InlineExecutor.created_with = []

    def fail(*_args, **_kwargs):
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(parallel_hla, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(parallel_hla, "evaluate_model", fail)

    with pytest.raises(RuntimeError, match="evaluation failed"):
        parallel_hla.run_hla_evaluations([_task("broken")], workers=3)
