# -*- coding: utf-8 -*-
"""parallel.py

This script contains utility functions for parallel processing.
"""

import contextlib
from itertools import islice
from typing import Any, Callable, Generator, Iterable, List

import joblib
from joblib import Parallel, delayed
from tqdm import tqdm


def batched(iterable, n):
    # Raises ValueError if n < 1
    if n < 1:
        raise ValueError("n must be at least one")
    # Create iterator from the iterable
    it = iter(iterable)
    # Yield batches until the iterator is exhausted
    while batch := tuple(islice(it, n)):
        yield batch


def flatten_lists(lists: List[List[Any]]) -> List[Any]:
    """Flatten a list of nested lists.

    Parameters
    ----------
    lists : List[List[Any]]
        List of lists to flatten.

    Returns
    -------
    List[Any]
        Flattened list containing all elements from nested lists.
    """
    flattened = []
    for sublist in lists:
        if isinstance(sublist, list):
            flattened.extend(sublist)
        else:
            flattened.append(sublist)
    return flattened


def make_chunks(lst: List[Any], n: int) -> List[List[Any]]:
    """Create chunks of a specified size from a list.

    Parameters
    ----------
    l : List[Any]
        The input list to create chunks from.
    n : int
        The size of each chunk.

    Returns
    -------
    List[List[Any]]
        A list of chunks, each containing up to 'n' elements.

    Notes
    -----
    If the length of the list is not evenly divisible by the chunk size,
    the last chunk may have fewer elements.
    """
    chunks = [lst[i : i + n] for i in range(0, len(lst), n)]
    return chunks


@contextlib.contextmanager
def tqdm_joblib(tqdm_object: tqdm) -> Generator[tqdm, None, None]:
    """Context manager to patch joblib to report into tqdm progress bar.

    The code for the context manager is adapted from a Stack Overflow answer:
    https://stackoverflow.com/a/58936697

    Parameters
    ----------
    tqdm_object : tqdm
        The tqdm object that will display the progress.

    Yields
    -------
    tqdm
        The same tqdm object, after joblib has been patched.

    Examples
    --------
    >>> with tqdm_joblib(tqdm(total=10)) as progress_bar:
    ...     # joblib code here
    """

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        """Inner callback class for updating tqdm progress during joblib execution."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Initialize the callback, forwarding arguments to the parent class."""
            super().__init__(*args, **kwargs)

        def __call__(self, *args: Any, **kwargs: Any) -> None:
            """Update tqdm progress upon batch completion."""
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def distribute_function(
    func: Callable,
    X: Iterable,
    n_jobs: int,
    description: str = "",
    total: int = 1,
    use_enumerate: bool = False,
    **kwargs,
) -> Any:
    """Distributes function `func` over iterable `X` using `n_jobs` cores.

    Parameters
    ----------
    func : Callable
        Function to be distributed
    X : Iterable
        Iterable over which the function is distributed
    n_jobs : int
        Number of cores to use
    description : str, optional
        Description of the progress. Default is "".
    total : int, optional
        Total number of elements in `X`. Default is 1.
    use_enumerate : bool, optional
        Whether to enumerate over X and pass index to func. Default is False.
    **kwargs
        Additional keyword arguments passed to func.

    Returns
    -------
    Any
        Result of the `func` applied to `X`.
    """

    if total == 1:
        total = len(X)  # type: ignore

    with tqdm_joblib(tqdm(desc=description, total=total)):
        if use_enumerate:
            Xt = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(func)(idx, x, **kwargs) for idx, x in enumerate(X)
            )
        else:
            Xt = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(func)(x, **kwargs) for x in X
            )
    return Xt
