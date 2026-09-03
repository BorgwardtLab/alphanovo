"""data.py.

This script contains utility functions for parallel processing.
"""

import contextlib
import csv
import datetime
import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable
from typing import Any

import joblib
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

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
    missing = {"spec_idx", PREDICTION_COLUMN_SCORE} - set(df.columns)
    if missing:
        raise ValueError(f"Predictions DataFrame missing required columns: {sorted(missing)}")

    df = df.copy()
    df[PREDICTION_COLUMN_SCORE] = pd.to_numeric(df[PREDICTION_COLUMN_SCORE], errors="raise")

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


_PREDICTION_SHA256_COLUMN = "prediction_sha256"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(directory: Path, filename: str) -> Path:
    descriptor, raw_path = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=directory)
    os.close(descriptor)
    return Path(raw_path)


def _backup_path(path: Path) -> Path | None:
    if not path.exists():
        return None
    backup = _temporary_path(path.parent, path.name)
    backup.unlink()
    try:
        os.link(path, backup)
    except OSError:
        shutil.copyfile(path, backup)
    return backup


def _prediction_row_count(path: Path) -> int | None:
    try:
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if not header or len(set(header)) != len(header):
                return None
            row_count = 0
            for row in reader:
                if len(row) != len(header):
                    return None
                row_count += 1
    except (OSError, UnicodeError, csv.Error):
        return None
    return row_count


def result_artifacts_complete(
    path: Path,
    name: str,
    *,
    expected_predictions: int | None = None,
) -> bool:
    """Check that a saved result is a complete, matching artifact pair.

    Parameters
    ----------
    path : Path
        Directory containing the per-result CSV files.
    name : str
        Result name used as the CSV filename prefix.
    expected_predictions : int, optional
        Required number of prediction rows. If omitted, cardinality is not
        checked against an external source.

    Returns
    -------
    bool
        ``True`` only when both CSVs parse, the prediction row count matches
        ``expected_predictions`` when supplied, and the metrics completion
        marker contains the prediction file's SHA-256 digest.
    """
    prediction_path = path / f"{name}_predictions.csv"
    metrics_path = path / f"{name}_metrics.csv"
    if not prediction_path.is_file() or not metrics_path.is_file():
        return False

    row_count = _prediction_row_count(prediction_path)
    if row_count is None or (expected_predictions is not None and row_count != expected_predictions):
        return False

    try:
        metrics = pd.read_csv(metrics_path, index_col=0)
        if "value" not in metrics or _PREDICTION_SHA256_COLUMN not in metrics:
            return False
        pd.to_numeric(metrics["value"], errors="raise")
        digests = metrics[_PREDICTION_SHA256_COLUMN].dropna().astype(str).unique()
        return len(digests) == 1 and digests[0] == _sha256_file(prediction_path)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
        return False


def _metric_float(value: object) -> float:
    """Coerce one metric value to a Python float.

    Lightning hands metrics back as 0-d tensors, and writing one into the metrics CSV persists the
    repr ``tensor(0.8535)`` instead of a number, which every downstream reader then has to undo.
    Unwrapping is by duck typing rather than ``isinstance(value, torch.Tensor)`` so that this module
    stays importable without torch: converters reach it through ``make_chunks`` and
    ``distribute_function``, and paying for a torch import there is what moved the tensor helpers out
    to :mod:`alphanovo.utils.data_tensors`. Numpy scalars expose ``.item()`` too, so they come along.
    """
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


@dataclass
class Results:
    """Results of a model evaluation."""

    metrics: dict[str, object] | None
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

    def format_metrics(self, metrics: dict[str, object]) -> pd.DataFrame:
        """Flatten the metrics dictionary into a DataFrame with Python float values.

        Nested dicts are flattened to ``metric_subkey`` keys. Tensor values are
        converted to Python floats via ``.item()`` so that CSV serialisation never
        produces ``"tensor(0.5)"`` strings.

        Parameters
        ----------
        metrics : dict[str, object]
            Metric names to scalars, or to nested dicts of scalars. Values may be Python numbers or
            0-d tensors; both are coerced with :func:`_metric_float`.

        Returns
        -------
        pd.DataFrame
            Single-column DataFrame indexed by metric name with ``float`` values.
        """
        flat_metrics: dict[str, float] = {}
        for metric_name, value in metrics.items():
            if isinstance(value, dict):
                for k, v in value.items():
                    flat_metrics[f"{metric_name}_{k}"] = _metric_float(v)
            else:
                flat_metrics[metric_name] = _metric_float(value)
        return pd.DataFrame.from_dict(flat_metrics, orient="index", columns=["value"])

    def save_metrics(self, path: Path) -> None:
        """Atomically bind metrics to an existing prediction artifact.

        Parameters
        ----------
        path : Path
            Directory containing ``{name}_predictions.csv`` and receiving
            ``{name}_metrics.csv``.

        Raises
        ------
        FileNotFoundError
            If the prediction artifact does not exist.
        ValueError
            If the result has no name or metrics.
        RuntimeError
            If the prediction artifact changes while metrics are serialized.
        """
        if self.name is None:
            raise ValueError("a result name is required to save metrics")
        if self.metrics_df is None:
            raise ValueError("metrics are required to save metrics")

        prediction_path = path / f"{self.name}_predictions.csv"
        metrics_path = path / f"{self.name}_metrics.csv"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"prediction artifact is missing: {prediction_path}")

        prediction_digest = _sha256_file(prediction_path)
        metrics_tmp = _temporary_path(path, metrics_path.name)
        try:
            metrics_to_publish = self.metrics_df.assign(**{_PREDICTION_SHA256_COLUMN: prediction_digest})
            metrics_to_publish.to_csv(metrics_tmp)
            if _sha256_file(prediction_path) != prediction_digest:
                raise RuntimeError(f"prediction artifact changed while producing metrics: {prediction_path}")
            os.replace(metrics_tmp, metrics_path)
        finally:
            metrics_tmp.unlink(missing_ok=True)

    def save(self, path: Path) -> None:
        """Atomically publish predictions and metrics as a matched pair.

        Both CSVs are serialized to same-directory temporary files before any
        published artifact is changed. Predictions are replaced first and the
        metrics CSV, which records the prediction digest, is replaced last as
        the completion marker. If an ordinary replacement failure occurs, any
        previous artifacts are restored.

        Parameters
        ----------
        path : Path
            Directory in which to publish the result CSV files.
        """
        path.mkdir(parents=True, exist_ok=True)
        prediction_path = path / f"{self.name}_predictions.csv"
        metrics_path = path / f"{self.name}_metrics.csv"
        prediction_tmp = _temporary_path(path, prediction_path.name)
        metrics_tmp: Path | None = None
        prediction_backup: Path | None = None
        metrics_backup: Path | None = None
        try:
            self.predictions.to_csv(prediction_tmp, index=False)
            if self.metrics_df is None:
                metrics_path.unlink(missing_ok=True)
                os.replace(prediction_tmp, prediction_path)
                return

            prediction_digest = _sha256_file(prediction_tmp)
            metrics_tmp = _temporary_path(path, metrics_path.name)
            metrics_to_publish = self.metrics_df.assign(**{_PREDICTION_SHA256_COLUMN: prediction_digest})
            metrics_to_publish.to_csv(metrics_tmp)

            prediction_backup = _backup_path(prediction_path)
            metrics_backup = _backup_path(metrics_path)
            try:
                os.replace(prediction_tmp, prediction_path)
                os.replace(metrics_tmp, metrics_path)
            except BaseException:
                if prediction_backup is None:
                    prediction_path.unlink(missing_ok=True)
                else:
                    os.replace(prediction_backup, prediction_path)
                    prediction_backup = None
                if metrics_backup is None:
                    metrics_path.unlink(missing_ok=True)
                else:
                    os.replace(metrics_backup, metrics_path)
                    metrics_backup = None
                raise
        finally:
            prediction_tmp.unlink(missing_ok=True)
            if metrics_tmp is not None:
                metrics_tmp.unlink(missing_ok=True)
            if prediction_backup is not None:
                prediction_backup.unlink(missing_ok=True)
            if metrics_backup is not None:
                metrics_backup.unlink(missing_ok=True)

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
