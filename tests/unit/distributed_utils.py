"""Shared helpers for multi-process NCCL tests.

Centralizes the spawn/timeout/crash-guard/drain boilerplate that every distributed
test needs, so individual tests only declare their worker, inputs, and assertions.
"""

import socket
import time
from collections.abc import Callable
from multiprocessing import get_context
from typing import Any

import pytest


def find_free_port() -> int:
    """Return an available localhost TCP port for a process-group init method.

    The port is released before the caller binds it, so another process can grab it
    in between. The window is microseconds against a large ephemeral range, which is
    an accepted risk; a collision surfaces as a rendezvous error or as
    ``run_spawn_workers``'s timeout, never a silent hang.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_spawn_workers(
    target: Callable[..., None],
    *,
    extra_args: tuple = (),
    world_size: int = 2,
    timeout: float = 30.0,
    hang_message: str | None = None,
) -> list[Any]:
    """Spawn ``world_size`` worker processes, guard against hangs/crashes, and return their results.

    Each process runs ``target(rank, world_size, init_method, *extra_args, queue)``. The worker is
    expected to put exactly one result on ``queue``. The call fails the test (via ``pytest.fail``)
    if any process is still alive after ``timeout`` seconds or exits with a non-zero code.

    Parameters
    ----------
    target : Callable[..., None]
        Module-level worker function (must be importable for the spawn start method).
    extra_args : tuple, optional
        Extra positional arguments inserted between ``init_method`` and ``queue``.
    world_size : int, optional
        Number of processes to spawn.
    timeout : float, optional
        Seconds to wait before declaring a hang and terminating the processes.
    hang_message : str | None, optional
        Message used when failing on a hang; a generic message is used if omitted.

    Returns
    -------
    list[Any]
        One result per rank, in queue-drain order (not necessarily rank order).
    """
    init_method = f"tcp://127.0.0.1:{find_free_port()}"
    ctx = get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=target, args=(rank, world_size, init_method, *extra_args, queue))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and any(p.is_alive() for p in procs):
        time.sleep(0.1)

    if any(p.is_alive() for p in procs):
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=5)
        pytest.fail(hang_message or f"Distributed workers appear to have hung (timeout={timeout}s).")

    exit_codes = [p.exitcode for p in procs]
    if any(code != 0 for code in exit_codes):
        pytest.fail(f"One or more distributed workers failed: exit_codes={exit_codes}")

    return [queue.get_nowait() for _ in range(world_size)]
