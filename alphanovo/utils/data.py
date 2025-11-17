"""parallel.py.

This script contains utility functions for parallel processing.
"""

import ast
import contextlib
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytz
import torch
from joblib import Parallel, delayed
from loguru import logger
from tqdm import tqdm


def _tensor_to_list(val: torch.Tensor | list) -> list:
    return val.tolist() if isinstance(val, torch.Tensor) else val  # type: ignore possibly-unbound-attribute


def coerce_token_sequences(values: Iterable[Any], *, dtype: torch.dtype = torch.long) -> list[torch.Tensor]:
    """
    Normalize raw token sequences into detached 1D tensors.

    Parameters
    ----------
    values : Iterable[Any]
        Collection containing tensors, array-like objects, or stringified lists.
    dtype : torch.dtype, optional
        Target tensor dtype, by default ``torch.long``.

    Returns
    -------
    list[torch.Tensor]
        List of 1D tensors suitable for downstream metric computation.

    Examples
    --------
    >>> values = [[1, 2, 3], [4, 5, 6]]
    >>> coerce_token_sequences(values)
    [tensor([1, 2, 3]), tensor([4, 5, 6])]
    """
    tensors: list[torch.Tensor] = []
    for value in values:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            tensors.append(torch.empty(0, dtype=dtype))
            continue

        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(dtype=dtype)
        else:
            parsed = value
            if isinstance(value, str):
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError) as exc:  # pragma: no cover - defensive path
                    raise ValueError(f"Failed to parse token sequence literal: {value}") from exc
            tensor = torch.as_tensor(parsed, dtype=dtype)

        tensors.append(tensor.reshape(-1))
    return tensors


def batched(iterable: Iterable[Any], n: int) -> Generator[tuple[Any, ...], None, None]:
    # Raises ValueError if n < 1
    if n < 1:
        raise ValueError("n must be at least one")
    # Create iterator from the iterable
    it = iter(iterable)
    # Yield batches until the iterator is exhausted
    while batch := tuple(islice(it, n)):
        yield batch


def flatten_lists(lists: list[list[Any]]) -> list[Any]:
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


def make_chunks(lst: list[Any], n: int) -> list[list[Any]]:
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
    return [lst[i : i + n] for i in range(0, len(lst), n)]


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
    ------
    tqdm
        The same tqdm object, after joblib has been patched.

    Examples
    --------
    >>> with tqdm_joblib(tqdm(total=10)) as progress_bar:
    ...     # joblib code here
    """

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        """Inner callback class for updating tqdm progress during joblib execution."""

        def __init__(self, *args, **kwargs) -> None:
            """Initialize the callback, forwarding arguments to the parent class."""
            super().__init__(*args, **kwargs)

        def __call__(self, *args, **kwargs) -> None:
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


def distribute_function(  # noqa: PLR0913 # Too many arguments
    func: Callable,
    X: Iterable,  # noqa: N803
    n_jobs: int,
    description: str = "",
    total: int = 1,
    *,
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
            xt = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(func)(idx, x, **kwargs) for idx, x in enumerate(X))
        else:
            xt = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(func)(x, **kwargs) for x in X)
    return xt


@dataclass
class Results:
    """Results of a model evaluation."""

    metrics: dict[str, float] | None
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    timestamp: str = datetime.now(tz=pytz.utc).strftime("%Y-%m-%d_%H-%M-%S")
    name: str | None = None
    runtime: timedelta | None = None

    def __post_init__(self) -> None:
        if self.metrics is not None:
            self.metrics_df = self.format_metrics(self.metrics)
        else:
            self.metrics_df = None

    def format_metrics(self, metrics: dict[str, float]) -> pd.DataFrame:
        """Flatten the metrics dictionary."""
        flat_metrics = {}
        for metric_name, value in metrics.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    flat_metrics[f"{metric_name}_{k}"] = v
            else:
                flat_metrics[metric_name] = value
        return pd.DataFrame.from_dict(flat_metrics, orient="index", columns=["value"])

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self.metrics_df is not None:
            self.metrics_df.to_csv(path / f"{self.name}_metrics.csv")
        self.predictions.to_csv(path / f"{self.name}_predictions.csv", index=False)

    def log_results(self) -> None:
        logger.info(f"Results for {self.name}:")
        logger.info(f"Timestamp: {self.timestamp}")
        for metric_name, value in self.metrics_df.to_dict().items():
            if isinstance(value, dict):
                logger.info(f"{metric_name}:")
                for k, v in value.items():
                    logger.info(f"  {k}: {v}")
            else:
                logger.info(f"{metric_name}: {value}")
