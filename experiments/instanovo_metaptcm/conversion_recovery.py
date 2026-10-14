"""Durable receipts and bounded interruption handling for data conversion."""

import hashlib
import json
import multiprocessing
import signal
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256

RECEIPT_VERSION = 1
_WORKER_STOP_REQUESTED = False


class ConversionInterrupted(RuntimeError):
    """Conversion stopped at a durable boundary and can be resumed."""


def content_sha256(value: Any) -> str:
    """Fingerprint JSON-compatible values independently of dictionary order."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_receipt(path: Path, payload: dict[str, Any]) -> None:
    """Commit a checksum-protected JSON receipt atomically."""
    atomic_write_json(path, {"payload": payload, "payload_sha256": content_sha256(payload)})


def read_receipt(path: Path) -> dict[str, Any]:
    """Reject malformed or altered committed receipts."""
    try:
        envelope = json.loads(path.read_text())
        payload = envelope["payload"]
        expected = envelope["payload_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Corrupt committed conversion receipt: {path}") from error
    try:
        valid = isinstance(payload, dict) and content_sha256(payload) == expected
    except (ValueError, TypeError) as error:
        raise ValueError(f"Corrupt committed conversion receipt: {path}") from error
    if not valid:
        raise ValueError(f"Corrupt committed conversion receipt: {path}")
    return payload


def check_stop(stop_file: Path | None) -> None:
    """Stop before another unsafe unit of work begins."""
    if _WORKER_STOP_REQUESTED or (stop_file is not None and stop_file.exists()):
        raise ConversionInterrupted(
            "Conversion stop requested; resume the existing output directory."
        )


def _worker_signal(signum: int, frame: Any) -> None:
    global _WORKER_STOP_REQUESTED
    _WORKER_STOP_REQUESTED = True


def _initialize_worker() -> None:
    global _WORKER_STOP_REQUESTED
    _WORKER_STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _worker_signal)
    signal.signal(signal.SIGUSR1, _worker_signal)


@dataclass
class StopRequest:
    """Signal handlers change only this local flag; normal code performs I/O."""

    signum: int | None = None

    def handle_signal(self, signum: int, frame: Any) -> None:
        self.signum = signum

    def publish(self, path: Path) -> None:
        if self.signum is not None and not path.exists():
            atomic_write_json(path, {"signal": self.signum})
        check_stop(path)


@contextmanager
def conversion_signals() -> Iterator[StopRequest]:
    """Restore callers' signal handlers after the conversion coordinator exits."""
    request = StopRequest()
    previous = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGUSR1)}
    for number in previous:
        signal.signal(number, request.handle_signal)
    try:
        yield request
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _record_progress(path: Path, phase: str, completed: int, total: int, status: str) -> None:
    atomic_write_json(
        path, {"phase": phase, "completed_tasks": completed, "total_tasks": total, "status": status}
    )


def _execute_sequential(
    function: Callable,
    tasks: list,
    request: StopRequest,
    stop_file: Path,
    progress_path: Path,
    phase: str,
) -> list:
    results = []
    try:
        for task in tasks:
            request.publish(stop_file)
            results.append(function(task))
            _record_progress(progress_path, phase, len(results), len(tasks), "running")
        request.publish(stop_file)
    except BaseException:
        if not stop_file.exists():
            atomic_write_json(stop_file, {"reason": "coordinator_stopped"})
        _record_progress(progress_path, phase, len(results), len(tasks), "interrupted")
        raise
    assert len(results) == len(tasks)
    assert all(result is not None for result in results)
    return results


def execute_tasks(
    function: Callable,
    tasks: list[Any],
    workers: int,
    request: StopRequest,
    stop_file: Path,
    progress_path: Path,
    phase: str,
) -> list[Any]:
    """Keep at most one submitted task per worker and return results in task order."""
    assert workers > 0
    assert tasks
    results: list[Any] = [None] * len(tasks)
    completed = 0
    if workers == 1:
        return _execute_sequential(function, tasks, request, stop_file, progress_path, phase)
    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=multiprocessing.get_context("fork"),
        initializer=_initialize_worker,
    )
    pending = {}
    next_index = 0
    try:
        while pending or next_index < len(tasks):
            request.publish(stop_file)
            while len(pending) < workers and next_index < len(tasks):
                pending[pool.submit(function, tasks[next_index])] = next_index
                next_index += 1
            done, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                results[index] = future.result()
                completed += 1
                _record_progress(progress_path, phase, completed, len(tasks), "running")
    except BaseException:
        if not stop_file.exists():
            atomic_write_json(stop_file, {"reason": "coordinator_stopped"})
        for future in pending:
            future.cancel()
        _record_progress(progress_path, phase, completed, len(tasks), "interrupted")
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    assert all(result is not None for result in results)
    return results


@dataclass(frozen=True)
class SourceHashTask:
    """One source file in the immutable conversion plan."""

    source: Path
    receipt: Path
    plan_sha256: str
    source_stat: dict[str, int]
    stop_file: Path


def source_stat(path: Path) -> dict[str, int]:
    """Record size and modification time without changing the source file."""
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def hash_source(task: SourceHashTask) -> dict[str, Any]:
    """Validate an earlier source hash or persist a newly frozen one."""
    check_stop(task.stop_file)
    expected = {
        "source_path": str(task.source),
        "source_stat": task.source_stat,
        "plan_sha256": task.plan_sha256,
    }
    prior = read_receipt(task.receipt) if task.receipt.exists() else None
    if prior is not None and {key: prior[key] for key in expected} != expected:
        raise ValueError(f"Mismatched committed source provenance: {task.receipt}")
    if source_stat(task.source) != task.source_stat:
        raise ValueError(f"Source changed since the conversion plan was frozen: {task.source}")
    digest = file_sha256(task.source)
    check_stop(task.stop_file)
    if source_stat(task.source) != task.source_stat:
        raise ValueError(f"Source changed while hashing: {task.source}")
    if prior is not None and prior["source_sha256"] != digest:
        raise ValueError(f"Source hash changed: {task.source}")
    result = {**expected, "source_sha256": digest}
    if prior is None:
        write_receipt(task.receipt, result)
    return result
