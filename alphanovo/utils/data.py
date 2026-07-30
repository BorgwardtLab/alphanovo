"""data.py.

This script contains utility functions for parallel processing.
"""

import ast
import contextlib
import datetime
import hashlib
import json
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


def prediction_completion_path(predictions_path: Path) -> Path:
    """Return the completion-sidecar path for a prediction CSV.

    Parameters
    ----------
    predictions_path : pathlib.Path
        Prediction CSV path.

    Returns
    -------
    pathlib.Path
        Sibling JSON sidecar path.
    """
    return predictions_path.with_name(f"{predictions_path.name}.complete.json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _temporary_sibling(path: Path) -> Path:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    return Path(temporary)


def _atomic_csv(table: pd.DataFrame, path: Path, *, index: bool) -> tuple[str, int]:
    temporary = _temporary_sibling(path)
    try:
        table.to_csv(temporary, index=index)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        digest = _sha256_file(temporary)
        size = temporary.stat().st_size
        os.replace(temporary, path)
        _fsync_directory(path.parent)
        return digest, size
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    temporary = _temporary_sibling(path)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _prediction_completion(
    predictions: pd.DataFrame,
    *,
    sha256: str,
    size: int,
    prediction_source: dict[str, object],
) -> dict[str, object]:
    if "spec_idx" not in predictions:
        raise ValueError("prediction completion evidence requires a spec_idx column")
    if predictions["spec_idx"].isna().any():
        raise ValueError("prediction completion evidence requires non-missing spec_idx values")
    if set(prediction_source) != {
        "expected_spec_idx_count",
        "inference_batches_complete",
        "source_files",
    }:
        raise ValueError("prediction source evidence has an unsupported schema")
    expected = prediction_source["expected_spec_idx_count"]
    source_files = prediction_source["source_files"]
    if (
        not isinstance(expected, int)
        or isinstance(expected, bool)
        or expected < 1
        or not isinstance(prediction_source["inference_batches_complete"], bool)
        or not isinstance(source_files, list)
        or not source_files
    ):
        raise ValueError("prediction source evidence is invalid")
    if any(
        not isinstance(identity, dict)
        or set(identity) != {"path", "sha256", "size", "mtime_ns"}
        or not isinstance(identity["path"], str)
        or not Path(identity["path"]).is_absolute()
        or not isinstance(identity["sha256"], str)
        or len(identity["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in identity["sha256"])
        or not isinstance(identity["size"], int)
        or isinstance(identity["size"], bool)
        or identity["size"] < 0
        or not isinstance(identity["mtime_ns"], int)
        or isinstance(identity["mtime_ns"], bool)
        for identity in source_files
    ):
        raise ValueError("prediction source file identities are invalid")
    if "beam_rank" in predictions:
        beam_rank = pd.to_numeric(predictions["beam_rank"], errors="raise")
        rank_zero_count = int(beam_rank.eq(0).sum())
    else:
        rank_zero_count = len(predictions)
    spec_idx_count = int(predictions["spec_idx"].nunique())
    complete = (
        prediction_source["inference_batches_complete"] and rank_zero_count == expected and spec_idx_count == expected
    )
    return {
        "version": 2,
        "sha256": sha256,
        "size": size,
        "row_count": len(predictions),
        "rank_zero_count": rank_zero_count,
        "spec_idx_count": spec_idx_count,
        "expected_spec_idx_count": expected,
        "inference_batches_complete": prediction_source["inference_batches_complete"],
        "source_files": source_files,
        "score_population_complete": complete,
    }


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

    def save(
        self,
        path: Path,
        *,
        prediction_source: dict[str, object] | None = None,
    ) -> None:
        """Atomically persist metrics, predictions, and completion evidence.

        Parameters
        ----------
        path : pathlib.Path
            Output directory.
        prediction_source : dict[str, object] or None, optional
            Immutable source-file identities, independently derived expected
            spectrum count, and inference batch-completion evidence. ``None``
            suppresses completion evidence for non-inference callers.
        """
        path.mkdir(parents=True, exist_ok=True)
        if self.metrics_df is not None:
            _atomic_csv(self.metrics_df, path / f"{self.name}_metrics.csv", index=True)
        predictions_path = path / f"{self.name}_predictions.csv"
        completion_path = prediction_completion_path(predictions_path)
        if completion_path.exists():
            completion_path.unlink()
            _fsync_directory(path)
        digest, size = _atomic_csv(self.predictions, predictions_path, index=False)
        if prediction_source is None:
            return
        completion = _prediction_completion(
            self.predictions,
            sha256=digest,
            size=size,
            prediction_source=prediction_source,
        )
        _atomic_json(completion, completion_path)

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
