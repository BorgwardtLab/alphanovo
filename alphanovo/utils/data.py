"""data.py.

This script contains utility functions for parallel processing.
"""

import contextlib
import datetime
import json
import math
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, SupportsFloat

import joblib
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

type MetricValues = dict[str, SupportsFloat | dict[str, SupportsFloat]]

PREDICTION_COLUMN_SCORE = "score"
PREDICTION_COLUMN_PEPTIDE_UNMODIFIED = "peptide_prediction_detokenized_unmodified"
PREDICTION_COLUMN_PEPTIDE_MODIFIED = "peptide_prediction_detokenized"
PREDICTION_COLUMN_BAGS = "sequence_with_bags"
PREDICTION_COLUMN_ACQUISITION = "raw_name"


def canonicalize_predictions(
    df: pd.DataFrame,
    *,
    beam_zero_only: bool = True,
) -> pd.DataFrame:
    """Sort predictions and require unique original spectrum identities.

    Parameters
    ----------
    df : pd.DataFrame
        Prediction table with ``spec_idx`` and ``score`` columns. Original source
        pairs, when present, identify spectra independently of numeric offsets.
    beam_zero_only : bool, optional
        If ``True`` (default), retain ``beam_rank == 0``. Otherwise keep all beams.
        Original source pairs must be unique per retained beam. Tables without
        original source metadata use their existing numeric-index deduplication.

    Returns
    -------
    pd.DataFrame
        Sorted and deduplicated prediction table.
    """
    missing = {"spec_idx", PREDICTION_COLUMN_SCORE} - set(df.columns)
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {sorted(missing)}")

    df = df.copy()
    df[PREDICTION_COLUMN_SCORE] = pd.to_numeric(df[PREDICTION_COLUMN_SCORE], errors="raise")

    if beam_zero_only and "beam_rank" in df.columns:
        df = df[df["beam_rank"] == 0]

    identity = ["source_file", "source_spectrum_id"] if "source_spectrum_id" in df else ["spec_idx"]
    sort_by = list(identity)
    ascending = [True] * len(identity)
    dedup_subset = list(identity)

    if not beam_zero_only:
        if "beam_rank" not in df.columns:
            raise ValueError("beam_zero_only=False requires a 'beam_rank' column")
        sort_by.append("beam_rank")
        ascending.append(True)
        dedup_subset.append("beam_rank")

    if "source_spectrum_id" in df and df.duplicated(dedup_subset).any():
        raise ValueError("Prediction table contains duplicate original spectrum identities")

    sort_by.append(PREDICTION_COLUMN_SCORE)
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


@dataclass
class Results:
    """Results of a model evaluation."""

    metrics: MetricValues | None
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    timestamp: str = datetime.datetime.now(tz=datetime.UTC).strftime("%Y-%m-%d_%H-%M-%S")
    name: str | None = None
    runtime: datetime.timedelta | None = None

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
            self.metrics_df = None

    def format_metrics(self, metrics: MetricValues) -> pd.DataFrame:
        """Convert scalar metrics to a single-column table.

        Parameters
        ----------
        metrics : MetricValues
            Scalar metrics or one level of nested metric dictionaries. Numeric values
            and scalar tensors are converted to floats.

        Returns
        -------
        pd.DataFrame
            A numeric ``value`` column indexed by metric name. Nested names become
            ``metric_subkey``.
        """
        flat_metrics: dict[str, float] = {}
        for metric_name, value in metrics.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    flat_metrics[f"{metric_name}_{k}"] = float(v)
            else:
                flat_metrics[metric_name] = float(value)
        return pd.DataFrame.from_dict(flat_metrics, orient="index", columns=["value"])

    def save(self, path: Path) -> None:
        """Save prediction and metric CSVs.

        When metrics are absent, save predictions and remove any existing metrics CSV.

        Parameters
        ----------
        path : Path
            Output directory, created if needed.
        """
        path.mkdir(parents=True, exist_ok=True)
        prediction_path = path / f"{self.name}_predictions.csv"
        metrics_path = path / f"{self.name}_metrics.csv"
        write_predictions(self.predictions, prediction_path)
        if self.metrics_df is None:
            metrics_path.unlink(missing_ok=True)
        else:
            self.metrics_df.to_csv(metrics_path)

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


def write_predictions(predictions: pd.DataFrame, path: Path) -> None:
    """Save native predictions with exact masses serialized as JSON arrays.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Native outputs; unresolved emitted masses use NaN in memory.
    path : pathlib.Path
        Prediction CSV destination. JSON null preserves unresolved residues.
    """
    predictions = predictions.copy()
    if "pred_masses" in predictions:
        predictions["pred_masses"] = predictions["pred_masses"].map(
            lambda masses: json.dumps([mass if math.isfinite(mass) else None for mass in masses], allow_nan=False)
        )
    predictions.to_csv(path, index=False)
