"""Seeded random number generators for DataLoader workers.

Each worker seeds Python's ``random`` and a numpy Generator from its torch seed, so data
augmentation is reproducible per worker.
"""

import random

import numpy as np
import torch

_numpy_generators: dict[int, np.random.Generator] = {}


def seed_worker(worker_id: int) -> None:
    """Initialize random number generators for a DataLoader worker.

    This function is intended to be used as the ``worker_init_fn`` argument
    to a PyTorch DataLoader. It seeds both a numpy Generator (stored in a
    module-level dict for later retrieval) and Python's ``random`` module.

    Parameters
    ----------
    worker_id : int
        The worker ID assigned by PyTorch's DataLoader.

    See Also
    --------
    get_worker_rng : Retrieve the seeded numpy Generator for the current worker.

    Example
    -------
    >>> import torch
    >>> from torch.utils.data import DataLoader, TensorDataset
    >>> from alphanovo.dataset.worker_random import seed_worker
    >>> dataset = TensorDataset(torch.arange(8))
    >>> loader = DataLoader(dataset, worker_init_fn=seed_worker, num_workers=0)
    >>> isinstance(loader, DataLoader)
    True
    """
    worker_seed = torch.initial_seed() % 2**32
    _numpy_generators[worker_id] = np.random.default_rng(worker_seed)
    random.seed(worker_seed)


def get_worker_rng() -> np.random.Generator:
    """Retrieve the seeded numpy Generator for the current DataLoader worker.

    This function returns the numpy random Generator that was initialized
    by :func:`seed_worker` for the current worker process. If called from
    the main process (i.e., outside a DataLoader worker), it returns the
    generator for worker ID 0.

    Returns
    -------
    np.random.Generator
        The seeded numpy random Generator for the current worker.

    Raises
    ------
    RuntimeError
        If called from a DataLoader worker whose ``worker_init_fn`` was not
        set to :func:`seed_worker`.

    See Also
    --------
    seed_worker : Initialize the random generators for a worker.

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.dataset.worker_random import get_worker_rng
    >>> rng = get_worker_rng()
    >>> isinstance(rng, np.random.Generator)
    True
    >>> rng.random(3).shape
    (3,)
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        wid = worker_info.id
        if wid not in _numpy_generators:
            raise RuntimeError(f"No RNG for worker {wid}. Pass worker_init_fn=seed_worker to your DataLoader.")
        return _numpy_generators[wid]
    if 0 not in _numpy_generators:
        _numpy_generators[0] = np.random.default_rng(torch.initial_seed() % 2**32)
    return _numpy_generators[0]
