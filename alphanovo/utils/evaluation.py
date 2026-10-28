"""Load independent reference labels and align spectrum predictions for mass scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from alphanovo.utils.labeled_spectra import read_labeled_spectra
from alphanovo.utils.mass_metrics import mass_precision_recall

SPECTRUM_KEYS = ["dataset", "species", "source_file", "source_spectrum_id"]
PSM_KEYS = [*SPECTRUM_KEYS, "sequence", "mods", "mod_sites"]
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


def _mass_vector(value: object) -> list[float]:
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
    return masses.tolist()


def load_references(entries: list[dict[str, str]], *, parent: Path = Path(".")) -> pd.DataFrame:
    """Keep one scoring PSM per source spectrum and distinct reference label.

    Parameters
    ----------
    entries : list[dict[str, str]]
        Each entry declares ``path`` to a labeled MGF/HDF, ``dataset`` and
        ``species``. The same complete cohort is used as native model input.
    parent : pathlib.Path
        Directory resolving relative configured paths.

    Returns
    -------
    pandas.DataFrame
        Source identities, parsed annotations, backbone IDs and residue masses,
        keeping the first occurrence of each PSM within its dataset/species.
        Distinct labels for one spectrum remain separate scoring entries.
        Unavailable acquisition charge never removes a reference.

    Notes
    -----
    The duplicate-spectrum audit is recorded at
    /fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20261015_acquisition/review/evidence/duplicate_spectra/duplicate-spectrum-audit.md.
    MetaPTCM aggregation propagated identical PSMs through overlapping result
    tables, repeated acquisition registrations and duplicate source libraries.
    Separately, MaxQuant primary/secondary assignments give some spectra distinct
    labels. Keep those assignments separately, as agreed with Misha; remove only
    repeated (source spectrum, sequence, mods, mod_sites) PSMs before scoring.
    Mass equivalence and I/L-normalized backbones do not define label equality.
    """
    if not isinstance(entries, list) or not entries:
        raise ValueError("references must be a nonempty list of labeled input entries")
    frames = []
    for entry in entries:
        path = Path(entry["path"]).expanduser()
        path = path if path.is_absolute() else parent / path
        frame = read_labeled_spectra(path)
        frame["dataset"], frame["species"] = entry["dataset"], entry["species"]
        frames.append(frame)
    references = pd.concat(frames, ignore_index=True)
    _validate_identity(references, {*PSM_KEYS, "target_masses", "backbone_id"}, "references")
    references = references.drop_duplicates(PSM_KEYS, keep="first", ignore_index=True)
    assert not references.duplicated(PSM_KEYS).any()
    return references


def align_predictions(path: Path | pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """Align one model's formatted predictions to every retained reference PSM.

    Parameters
    ----------
    path : pathlib.Path or pandas.DataFrame
        Table with spectrum keys and ``pred_masses``, optionally ``score`` and
        ``emitted``. Empty mass vectors are abstentions; null residues represent
        invalid emitted chemistry and remain in precision denominators. Missing
        spectrum identities become abstentions; a missing input file is an error.
    references : pandas.DataFrame
        Validated independent PSMs in the desired scoring order. A spectrum's
        prediction is compared separately against each distinct reference label.

    Returns
    -------
    pandas.DataFrame
        Every PSM in reference order, with absent predictions filled by
        empty mass vectors and NaN confidence. Extra or duplicate identities fail.
    """
    predictions = read_table(path) if isinstance(path, Path) else path.copy()
    if "pred_masses" not in predictions:
        if "peptide" not in predictions and not {
            "prediction_sequence",
            "prediction_mods",
            "prediction_mod_sites",
        } <= set(predictions):
            raise ValueError("predictions is missing columns: pred_masses or peptide annotations")
        predictions["pred_masses"] = _prediction_masses(predictions)
    _validate_identity(predictions, {*SPECTRUM_KEYS, "pred_masses"}, "predictions", allow_empty=True)
    if predictions.duplicated(SPECTRUM_KEYS).any():
        raise ValueError("predictions contain duplicate spectrum identities")
    reference_keys = pd.MultiIndex.from_frame(references[SPECTRUM_KEYS])
    prediction_keys = pd.MultiIndex.from_frame(predictions[SPECTRUM_KEYS])
    extra = prediction_keys.difference(reference_keys)
    if len(extra):
        raise ValueError(f"prediction population contains {len(extra)} spectra outside the reference cohort")
    predictions["pred_masses"] = predictions["pred_masses"].map(_mass_vector)
    emitted = predictions["pred_masses"].map(bool)
    if "emitted" in predictions:
        observed = predictions["emitted"].map({True: True, False: False, "True": True, "False": False})
        if observed.isna().any() or not observed.eq(emitted).all():
            raise ValueError("prediction emission flags disagree with their residue masses")
    columns = [*SPECTRUM_KEYS, "pred_masses"]
    if "score" in predictions:
        predictions["score"] = pd.to_numeric(predictions["score"].replace("", np.nan), errors="raise")
        columns.append("score")
    aligned = references.merge(predictions[columns], on=SPECTRUM_KEYS, how="left", sort=False, validate="many_to_one")
    present = reference_keys.isin(prediction_keys)
    aligned["pred_masses"] = [
        masses if included else [] for masses, included in zip(aligned["pred_masses"], present, strict=True)
    ]
    assert aligned[PSM_KEYS].equals(references[PSM_KEYS].reset_index(drop=True))
    return aligned


def _prediction_masses(predictions: pd.DataFrame) -> list[list[float]]:
    masses = []
    for prediction in predictions.to_dict("records"):
        if "peptide" in prediction:
            sequence, mods, sites, _ = parse_modified_sequence(prediction["peptide"])
            names, positions = ";".join(mods), ";".join(map(str, sites))
        else:
            sequence = prediction["prediction_sequence"]
            names, positions = prediction["prediction_mods"], prediction["prediction_mod_sites"]
        masses.append(reference_residue_masses(sequence, names, positions).tolist() if sequence else [])
    return masses


def evaluate_predictions(path: Path | pd.DataFrame, references: pd.DataFrame) -> dict[str, float]:
    """Score standardized predictions against every retained reference PSM.

    Parameters
    ----------
    path : pathlib.Path or pandas.DataFrame
        Predictions with original identities and exact residue masses or peptide labels.
    references : pandas.DataFrame
        Independent references returned by :func:`load_references`.

    Returns
    -------
    dict[str, float]
        Existing amino-acid and peptide mass precision/recall.
    """
    aligned = align_predictions(path, references)
    return mass_precision_recall(aligned["target_masses"].tolist(), aligned["pred_masses"].tolist())
