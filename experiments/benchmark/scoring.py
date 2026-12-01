"""Score and save benchmark PSMs through the shared mass metrics."""

from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.utils.mass_metrics import mass_match_counts, precision_recall_from_counts
from experiments.benchmark.evaluation import ENTRY_KEYS

HEADLINE_METRICS = {
    "pep_recall": "test/mass_precision_recall_batched_pep_recall",
    "pep_precision": "test/mass_precision_recall_batched_pep_precision",
    "aa_recall": "test/mass_precision_recall_batched_aa_recall",
    "aa_precision": "test/mass_precision_recall_batched_aa_prec",
}


def score_predictions(aligned: pd.DataFrame, model: str) -> pd.DataFrame:
    """Calculate mass-match counts for each retained reference PSM.

    Parameters
    ----------
    aligned : pandas.DataFrame
        Predictions aligned to the independent reference population by
        :func:`experiments.benchmark.evaluation.align_predictions`.
    model : str
        Canonical model name recorded in the scored output.

    Returns
    -------
    pandas.DataFrame
        Benchmark entry identities, correctness, emission, amino-acid counts and
        available native confidence. Shared mass scoring accepts known masses
        outside the model vocabulary and retains unresolved emissions as NaN.
    """
    if not model or aligned.empty:
        raise ValueError("scoring requires a model name and reference PSMs")
    frame = aligned.drop(columns=["pred_masses", "target_masses"]).copy()
    counts = mass_match_counts(aligned["target_masses"].tolist(), aligned["pred_masses"].tolist())
    frame["model"] = model
    frame["aa_matches"] = counts["aa_matched"]
    frame["aa_target"] = counts["aa_target"]
    frame["aa_predicted"] = counts["aa_predicted"]
    frame["is_correct"] = counts["pep_matched"].astype(bool)
    frame["emitted"] = counts["pep_emitted"].astype(bool)
    frame["pep_match"] = counts["pep_matched"].astype(np.int8)
    frame["pred_nonempty"] = counts["pep_emitted"].astype(np.int8)
    assert not (frame["is_correct"] & ~frame["emitted"]).any()
    return frame


def summarize_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce scored PSMs into the benchmark's long-format metric table.

    Parameters
    ----------
    frame : pandas.DataFrame
        Scored predictions with model, dataset and species identities.

    Returns
    -------
    pandas.DataFrame
        Model, dataset, species, metric and value records. Recall retains every
        reference PSM; precision retains its paired emitted predictions.
    """
    records = []
    for (model, dataset, species), group in frame.groupby(["model", "dataset", "species"], sort=False):
        values = precision_recall_from_counts(
            aa_target=int(group["aa_target"].sum()),
            aa_predicted=int(group["aa_predicted"].sum()),
            aa_matched=int(group["aa_matches"].sum()),
            pep_target=len(group),
            pep_emitted=int(group["pred_nonempty"].sum()),
            pep_matched=int(group["pep_match"].sum()),
        )
        values["aa_precision"] = values.pop("aa_prec")
        records.extend(
            {"model": model, "dataset": dataset, "species": species, "metric": HEADLINE_METRICS[metric], "value": value}
            for metric, value in values.items()
        )
    return pd.DataFrame(records, columns=["model", "dataset", "species", "metric", "value"])


def safe_name(value: str) -> str:
    """Validate a benchmark name used as a single path component.

    Parameters
    ----------
    value : str
        Model, dataset, species or group name.

    Returns
    -------
    str
        The supplied name.

    Raises
    ------
    ValueError
        If the name is empty, denotes a current or parent directory, or
        contains a path separator or null character.
    """
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or any(character in value for character in ("/", "\\", "\x00"))
    ):
        raise ValueError(f"benchmark names must be safe path components: {value!r}")
    return value


def _write_model_scores(root: Path, model: str, frame: pd.DataFrame) -> None:
    directory = root / "psm"
    directory.mkdir(parents=True, exist_ok=True)
    for dataset, group in frame.groupby("dataset", sort=False):
        path = directory / f"{safe_name(model)}_{safe_name(dataset)}.csv"
        group.to_csv(path, index=False)


def write_scores(root: Path, frames: dict[str, pd.DataFrame]) -> None:
    """Write scored PSMs and long-format metrics for the configured models.

    Parameters
    ----------
    root : pathlib.Path
        Destination directory, created when absent.
    frames : dict[str, pandas.DataFrame]
        Scored PSMs for each model on the same reference population.
    """
    assert frames
    reference_keys = pd.MultiIndex.from_frame(next(iter(frames.values()))[ENTRY_KEYS])
    assert len(reference_keys) > 0
    assert not reference_keys.has_duplicates
    assert all(pd.MultiIndex.from_frame(frame[ENTRY_KEYS]).equals(reference_keys) for frame in frames.values())
    root.mkdir(parents=True, exist_ok=True)
    for model, frame in frames.items():
        _write_model_scores(root, model, frame)
    master = pd.concat([summarize_scores(frame) for frame in frames.values()], ignore_index=True)
    master.to_csv(root / "master_table.csv", index=False)
    master.to_parquet(root / "master_table.parquet", index=False)
