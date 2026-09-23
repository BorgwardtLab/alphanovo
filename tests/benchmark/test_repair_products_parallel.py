from pathlib import Path
from typing import ClassVar

import pytest

from experiments.benchmark import repair_products


class _InlineExecutor:
    created_with: ClassVar[list[int]] = []

    def __init__(self, *, max_workers: int):
        self.created_with.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def map(self, function, items):
        return map(function, items)


def test_execute_parallel_assigns_disjoint_deterministic_records(tmp_path: Path, monkeypatch) -> None:
    _InlineExecutor.created_with = []
    (tmp_path / "0000.command.json").touch()
    observed = []

    def execute(command, directory, *, record_name=None):
        observed.append((command, directory, record_name))

    monkeypatch.setattr(repair_products.concurrent.futures, "ThreadPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(repair_products, "_execute", execute)
    commands = [["first"], ["second"], ["third"]]

    repair_products._execute_parallel(commands, tmp_path, workers=2)

    assert _InlineExecutor.created_with == [2]
    assert observed == [
        (["first"], tmp_path, "0001"),
        (["second"], tmp_path, "0002"),
        (["third"], tmp_path, "0003"),
    ]


def test_execute_parallel_rejects_nonpositive_workers_before_writes(tmp_path: Path) -> None:
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="workers must be positive"):
        repair_products._execute_parallel([["command"]], tmp_path, workers=0)

    assert not list(tmp_path.iterdir())


def test_execute_parallel_skips_executor_for_empty_commands(tmp_path: Path, monkeypatch) -> None:
    def unexpected_executor(*_args, **_kwargs):
        raise AssertionError("executor must not be created")

    monkeypatch.setattr(repair_products.concurrent.futures, "ThreadPoolExecutor", unexpected_executor)
    repair_products._execute_parallel([], tmp_path, workers=4)


def test_execute_parallel_propagates_command_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(repair_products.concurrent.futures, "ThreadPoolExecutor", _InlineExecutor)

    def fail(_command, _directory, *, record_name=None):
        raise RuntimeError(f"failed {record_name}")

    monkeypatch.setattr(repair_products, "_execute", fail)
    with pytest.raises(RuntimeError, match="failed 0000"):
        repair_products._execute_parallel([["broken"]], tmp_path, workers=1)
