"""data.py.

This script contains utility functions for parallel processing.
"""

import contextlib
from collections.abc import Callable, Generator, Iterable
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

PREDICTION_COLUMN_UNCALIBRATED_SCORE = "uncalibrated_score"
PREDICTION_COLUMN_CALIBRATED_SCORE = "calibrated_score"
PREDICTION_COLUMN_PEPTIDE_UNMODIFIED = "peptide_prediction_detokenized_unmodified"
PREDICTION_COLUMN_PEPTIDE_MODIFIED = "peptide_prediction_detokenized"
PREDICTION_COLUMN_BAGS = "sequence_with_bags"
PREDICTION_COLUMN_ACQUISITION = "raw_name"


def calibrated_score_cutoff(scores: np.ndarray, predicted_error: float) -> float:
    """Lowest calibrated score of the predictions accepted from the highest score down while their mean
    predicted error, 1 - score, stays at or below ``predicted_error``; infinite when none qualifies."""
    ordered = np.sort(scores)[::-1]
    mean_error = np.cumsum(1.0 - ordered) / np.arange(1, len(ordered) + 1)
    within = np.flatnonzero(mean_error <= predicted_error)
    return float(ordered[within[-1]]) if len(within) else float("inf")


def canonicalize_predictions(
    df: pd.DataFrame,
    *,
    beam_zero_only: bool = True,
) -> pd.DataFrame:
    """Sort and deduplicate a predictions DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Prediction table with ``spec_idx`` and ``uncalibrated_score`` columns.
    beam_zero_only : bool, optional
        If ``True`` (default), filter to ``beam_rank == 0`` and deduplicate on
        ``spec_idx``.  If ``False``, keep all beams and deduplicate on
        ``(spec_idx, beam_rank)``.

    Returns
    -------
    pd.DataFrame
        Sorted and deduplicated prediction table.
    """
    missing = {"spec_idx", PREDICTION_COLUMN_UNCALIBRATED_SCORE} - set(df.columns)
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {sorted(missing)}")

    df = df.copy()
    df[PREDICTION_COLUMN_UNCALIBRATED_SCORE] = pd.to_numeric(df[PREDICTION_COLUMN_UNCALIBRATED_SCORE], errors="raise")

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

    sort_by.append(PREDICTION_COLUMN_UNCALIBRATED_SCORE)
    ascending.append(False)

    df = df.sort_values(
        by=sort_by,
        ascending=ascending,
        kind="stable",
        ignore_index=True,
    )
    return df.drop_duplicates(subset=dedup_subset, keep="first", ignore_index=True)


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


def format_metrics(metrics: dict[str, Any]) -> pd.DataFrame:
    """Flatten dataset metrics into a one-column table.

    Parameters
    ----------
    metrics : dict
        Metric values by name, as floats or scalar tensors. A dict-valued metric
        contributes one row per entry, named ``<metric>_<key>``.

    Returns
    -------
    pd.DataFrame
        One float ``value`` column indexed by metric name.
    """
    flat_metrics: dict[str, float] = {}
    for metric_name, value in metrics.items():
        if isinstance(value, dict):
            for key, entry in value.items():
                flat_metrics[f"{metric_name}_{key}"] = float(entry)
        else:
            flat_metrics[metric_name] = float(value)
    return pd.DataFrame.from_dict(flat_metrics, orient="index", columns=["value"])
