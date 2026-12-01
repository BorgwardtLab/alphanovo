"""Map tasks over forked workers that share large read-only inputs with the parent.

Fork gives every worker the parent's memory, so indexes and evidence tables reach the
workers without pickling; only small task keys travel in messages. Workers read the
inputs with ``shared_inputs``. One shared-input set is active at a time, so stages
open these maps one after another, never nested.
"""

import gc
import multiprocessing
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import islice

_shared: dict = {}


def shared_inputs() -> dict:
    """Return the read-only inputs of the open ``forked_map``."""
    return _shared


@contextmanager
def forked_map(shared: dict, workers: int) -> Iterator[Callable[[Callable, Iterable], Iterator]]:
    """Open forked workers that inherit ``shared`` and yield an ordered map over them.

    The map queues at most two tasks per worker and yields results in task order, so
    memory stays bounded for long task streams. With one worker it runs in this
    process. ``shared`` is cleared when the context closes, including on failure.

    Parameters
    ----------
    shared : dict
        Read-only inputs for the tasks, returned by ``shared_inputs`` in every worker.
    workers : int
        Number of forked processes.

    Yields
    ------
    Callable
        ``map(function, tasks)`` returning an iterator of results in task order.

    Examples
    --------
    >>> from experiments.plasma.parallel import forked_map, shared_inputs
    >>> def scale(value):
    ...     return value * shared_inputs()["factor"]
    >>> with forked_map({"factor": 3}, workers=1) as ordered_map:
    ...     list(ordered_map(scale, [1, 2]))
    [3, 6]
    """
    global _shared  # noqa: PLW0603 - forked workers inherit module state, not arguments.
    _shared = shared
    try:
        if workers == 1:
            yield map
            return
        # Frozen objects stay out of collection, so workers do not copy the inherited pages.
        gc.collect()
        gc.freeze()
        try:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:

                def ordered_map(function: Callable, tasks: Iterable) -> Iterator:
                    pending = iter(tasks)
                    while batch := tuple(islice(pending, 2 * workers)):
                        yield from pool.map(function, batch)

                yield ordered_map
        finally:
            gc.unfreeze()
    finally:
        _shared = {}
