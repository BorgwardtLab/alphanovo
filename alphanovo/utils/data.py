"""data.py.

This script contains utility functions for parallel processing.
"""

import ast
import contextlib
import datetime
import os
import tempfile
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import torch
from joblib import Parallel, delayed
from loguru import logger
from tqdm import tqdm


def canonicalize_predictions(
    df: pd.DataFrame,
    *,
    beam_zero_only: bool = True,
) -> pd.DataFrame:
    """Sort and deduplicate a predictions DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Prediction table with ``spec_idx`` and ``score`` columns.
    beam_zero_only : bool, optional
        If ``True`` (default), filter to ``beam_rank == 0`` and deduplicate on
        ``spec_idx``.  If ``False``, keep all beams and deduplicate on
        ``(spec_idx, beam_rank)``.

    Returns
    -------
    pd.DataFrame
        Sorted and deduplicated prediction table.
    """
    missing = {"spec_idx", "score"} - set(df.columns)
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {sorted(missing)}")

    df = df.copy()
    df["score"] = pd.to_numeric(df["score"], errors="raise")

    if beam_zero_only and "beam_rank" in df.columns:
        df = df[df["beam_rank"] == 0]

    sort_by = ["spec_idx"]
    ascending = [True]
    dedup_subset = ["spec_idx"]

    if not beam_zero_only:
        if "beam_rank" not in df.columns:
            raise ValueError("beam_zero_only=False requires a 'beam_rank' column")
        sort_by.append("beam_rank")
        ascending.append(True)
        dedup_subset.append("beam_rank")

    sort_by.append("score")
    ascending.append(False)

    df = df.sort_values(
        by=sort_by,
        ascending=ascending,
        kind="stable",
        ignore_index=True,
    )
    return df.drop_duplicates(subset=dedup_subset, keep="first", ignore_index=True)


def _tensor_to_list(val: torch.Tensor | list) -> list:
    return val.tolist() if isinstance(val, torch.Tensor) else val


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
                parsed = ast.literal_eval(value)
            tensor = torch.as_tensor(parsed, dtype=dtype)

        tensors.append(tensor.reshape(-1))
    return tensors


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
    lst : list[Any]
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
def tqdm_joblib(tqdm_object: tqdm) -> Generator[tqdm]:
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
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback  # ty: ignore[invalid-assignment]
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
        total = len(X)

    with tqdm_joblib(tqdm(desc=description, total=total)):
        if use_enumerate:
            xt = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(func)(idx, x, **kwargs) for idx, x in enumerate(X))
        else:
            xt = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(func)(x, **kwargs) for x in X)
    return xt


def atomic_csv(table: pd.DataFrame, path: Path, *, index: bool) -> None:
    """Write a CSV that is either wholly present or absent, never truncated.

    Inference runs under SLURM, where a timeout, OOM kill or preemption can stop the process
    mid-write. A real 48k-row predictions table is 61 MB and takes 1.4 s to serialise on GPFS
    (~43 MB/s), and this write is the last thing an inference job does, so it overlaps exactly
    when wall-clock kills land. Renaming a fully written sibling means a killed job leaves the
    previous file or no file, rather than a short CSV that parses cleanly and silently
    undercounts PSMs downstream.
    """
    # The temporary must be a sibling so os.replace is a same-filesystem rename; mkstemp also
    # keeps concurrent writers of the same path from picking the same temporary name.
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(name)
    try:
        table.to_csv(temporary, index=index)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass
class Results:
    """Results of a model evaluation."""

    metrics: dict[str, float] | None
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    timestamp: str = datetime.datetime.now(tz=datetime.UTC).strftime("%Y-%m-%d_%H-%M-%S")
    name: str | None = None
    runtime: datetime.timedelta | None = None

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
        """Persist metrics and predictions, each written atomically.

        Parameters
        ----------
        path : pathlib.Path
            Output directory.
        """
        path.mkdir(parents=True, exist_ok=True)
        if self.metrics_df is not None:
            atomic_csv(self.metrics_df, path / f"{self.name}_metrics.csv", index=True)
        atomic_csv(self.predictions, path / f"{self.name}_predictions.csv", index=False)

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
