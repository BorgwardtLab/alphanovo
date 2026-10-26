"""Read model-independent benchmark references and formatted predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SPECTRUM_KEYS = ["dataset", "species", "spectrum_id"]
PSM_STATUSES = frozenset({"observed", "correctness_only", "unsweepable"})


def read_table(path: Path) -> pd.DataFrame:
    """Read a configured CSV or Parquet table without inferring its format.

    Parameters
    ----------
    path : pathlib.Path
        CSV or Parquet file.

    Returns
    -------
    pandas.DataFrame
        The saved table.
    """
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=dict.fromkeys(SPECTRUM_KEYS, str), keep_default_na=False)
    if path.is_dir() or path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"expected a CSV or Parquet input: {path}")


def _validate_identity(frame: pd.DataFrame, required: set[str], label: str, *, allow_empty: bool = False) -> None:
    missing = required.difference(frame)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if frame.empty and not allow_empty:
        raise ValueError(f"{label} contains no spectra")
    for name in SPECTRUM_KEYS:
        if not frame[name].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{label} {name} values must be nonempty strings")
    if frame.duplicated(SPECTRUM_KEYS).any():
        raise ValueError(f"{label} contains duplicate spectrum identities")


def _mass_vector(value: object, *, reference: bool) -> list[float]:
    vector = json.loads(value) if isinstance(value, str) else value
    if not isinstance(vector, (list, tuple, np.ndarray)):
        raise TypeError("residue masses must be an array, or a JSON array in CSV")
    if any(isinstance(mass, (bool, str)) for mass in vector):
        raise ValueError("residue masses must be numbers or null for an invalid predicted residue")
    try:
        masses = np.asarray([np.nan if mass is None else mass for mass in vector], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("residue masses must be numbers or null") from error
    if masses.ndim != 1 or np.isinf(masses).any():
        raise ValueError("residue masses must be one-dimensional and cannot contain infinity")
    if reference and (not len(masses) or not np.isfinite(masses).all() or (masses <= 0).any()):
        raise ValueError("reference masses must be nonempty, finite and positive")
    return masses.tolist()


def load_references(path: Path) -> pd.DataFrame:
    """Load the independent reference population and original peptide identities.

    Parameters
    ----------
    path : pathlib.Path
        Table with spectrum keys, ``target_masses`` and ``backbone_id``. Residue
        masses include terminal deltas on their adjacent residues. Backbone IDs
        retain the original reference sequence with I normalized to L.

    Returns
    -------
    pandas.DataFrame
        Validated references, preserving their configured spectrum order.
    """
    frame = read_table(path)
    _validate_identity(frame, {*SPECTRUM_KEYS, "target_masses", "backbone_id"}, "references")
    if {"pred_masses", "score", "emitted"}.intersection(frame):
        raise ValueError("references must not contain model predictions or confidence")
    alphabet = set("ACDEFGHKLMNPQRSTVWY")
    if (
        not frame["backbone_id"]
        .map(lambda value: isinstance(value, str) and bool(value) and set(value) <= alphabet)
        .all()
    ):
        raise ValueError("reference backbone IDs must be nonempty I/L-normalized peptide sequences")
    frame["target_masses"] = frame["target_masses"].map(lambda value: _mass_vector(value, reference=True))
    if not frame["target_masses"].map(len).eq(frame["backbone_id"].str.len()).all():
        raise ValueError("reference residue masses and peptide lengths differ")
    return frame


def align_predictions(path: Path, references: pd.DataFrame) -> pd.DataFrame:
    """Align one model's formatted predictions to every configured spectrum.

    Parameters
    ----------
    path : pathlib.Path
        Table with spectrum keys and ``pred_masses``, optionally ``score`` and
        ``emitted``. Empty mass vectors are abstentions; null residues represent
        invalid emitted chemistry and remain in precision denominators. Missing
        spectrum identities become abstentions; a missing input file is an error.
    references : pandas.DataFrame
        Validated independent references in the desired scoring order.

    Returns
    -------
    pandas.DataFrame
        Every reference in its original order, with absent predictions filled by
        empty mass vectors and NaN confidence. Extra or duplicate identities fail.
    """
    predictions = read_table(path)
    _validate_identity(predictions, {*SPECTRUM_KEYS, "pred_masses"}, "predictions", allow_empty=True)
    reference_keys = pd.MultiIndex.from_frame(references[SPECTRUM_KEYS])
    prediction_keys = pd.MultiIndex.from_frame(predictions[SPECTRUM_KEYS])
    extra = prediction_keys.difference(reference_keys)
    if len(extra):
        raise ValueError(f"prediction population contains {len(extra)} spectra outside the reference cohort")
    predictions["pred_masses"] = predictions["pred_masses"].map(lambda value: _mass_vector(value, reference=False))
    emitted = predictions["pred_masses"].map(bool)
    if "emitted" in predictions:
        observed = predictions["emitted"].map({True: True, False: False, "True": True, "False": False})
        if observed.isna().any() or not observed.eq(emitted).all():
            raise ValueError("prediction emission flags disagree with their residue masses")
    columns = [*SPECTRUM_KEYS, "pred_masses"]
    if "score" in predictions:
        predictions["score"] = pd.to_numeric(predictions["score"].replace("", np.nan), errors="raise")
        columns.append("score")
    aligned = references.merge(predictions[columns], on=SPECTRUM_KEYS, how="left", sort=False, validate="one_to_one")
    present = reference_keys.isin(prediction_keys)
    aligned["pred_masses"] = [
        masses if included else [] for masses, included in zip(aligned["pred_masses"], present, strict=True)
    ]
    assert pd.MultiIndex.from_frame(aligned[SPECTRUM_KEYS]).equals(reference_keys)
    return aligned
