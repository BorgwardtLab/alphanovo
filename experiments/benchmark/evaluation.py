"""Load independent reference labels and align spectrum predictions for mass scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from alphanovo.utils.mass_metrics import mass_precision_recall

ENTRY_KEYS = ["dataset", "species", "input_file", "input_entry_id"]
SPECTRUM_KEYS = ["dataset", "species", "source_file", "source_spectrum_id"]
ACQUISITION_KEYS = ["dataset", "source_file", "source_spectrum_id"]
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
        return pd.read_csv(
            path,
            dtype=dict.fromkeys([*ENTRY_KEYS, *SPECTRUM_KEYS, "sequence", "mods", "mod_sites"], str),
            keep_default_na=False,
        )
    if path.is_dir() or path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"expected a CSV or Parquet input: {path}")


def _validate_identity(frame: pd.DataFrame, required: set[str], label: str, *, allow_empty: bool = False) -> None:
    missing = required.difference(frame)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")
    if frame.empty and not allow_empty:
        raise ValueError(f"{label} contains no reference entries")
    for name in ENTRY_KEYS:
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
    """Load every prepared reference entry without selecting the population.

    Parameters
    ----------
    entries : list[dict[str, str]]
        Each entry declares a prepared CSV/Parquet ``path``, ``dataset`` and
        ``species``. Tables retain native input identifiers, acquisition metadata
        and complete ``sequence``, ``mods`` and ``mod_sites`` annotations.
    parent : pathlib.Path
        Directory resolving relative configured paths.

    Returns
    -------
    pandas.DataFrame
        References in configured order with exact masses and backbone groups.
        Separate entries for distinct labels of one acquisition spectrum survive.
    """
    if not isinstance(entries, list) or not entries:
        raise ValueError("references must be a nonempty list of prepared reference tables")
    frames = []
    for entry in entries:
        path = Path(entry["path"]).expanduser()
        path = path if path.is_absolute() else parent / path
        frame = read_table(path)
        for name in ("dataset", "species"):
            if name in frame:
                frame = frame.loc[frame[name].eq(entry[name])].copy()
            else:
                frame[name] = entry[name]
        if frame.empty:
            raise ValueError(f"reference table has no entries for {entry['dataset']}/{entry['species']}")
        frames.append(frame)
    references = pd.concat(frames, ignore_index=True)
    _validate_identity(references, {*ENTRY_KEYS, *PSM_KEYS}, "references")
    if references.duplicated(ENTRY_KEYS).any():
        raise ValueError("references contain duplicate benchmark entry identities")
    references["target_masses"] = [
        reference_residue_masses(row.sequence, row.mods, row.mod_sites).tolist()
        for row in references.itertuples(index=False)
    ]
    if references["target_masses"].map(len).eq(0).any():
        raise ValueError("references must contain nonempty peptide labels")
    references["backbone_id"] = references["sequence"].str.replace("I", "L", regex=False)
    assert not references.duplicated(ENTRY_KEYS).any()
    return references


def align_predictions(path: Path | pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """Align one model's formatted predictions to every retained reference PSM.

    Parameters
    ----------
    path : pathlib.Path or pandas.DataFrame
        Table with benchmark entry keys and ``pred_masses``, optionally ``score`` and
        ``emitted``. Empty mass vectors are abstentions; null residues represent
        invalid emitted chemistry and remain in precision denominators. Missing
        entry identities become abstentions; a missing input file is an error.
    references : pandas.DataFrame
        Prepared PSMs in the desired scoring order, including distinct labels
        assigned to separate input entries from one acquisition spectrum.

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
    _validate_identity(predictions, {*ENTRY_KEYS, "pred_masses"}, "predictions", allow_empty=True)
    if predictions.duplicated(ENTRY_KEYS).any():
        raise ValueError("predictions contain duplicate benchmark entry identities")
    reference_keys = pd.MultiIndex.from_frame(references[ENTRY_KEYS])
    prediction_keys = pd.MultiIndex.from_frame(predictions[ENTRY_KEYS])
    extra = prediction_keys.difference(reference_keys)
    if len(extra):
        raise ValueError(f"prediction population contains {len(extra)} benchmark entries outside the reference cohort")
    predictions["pred_masses"] = predictions["pred_masses"].map(_mass_vector)
    emitted = predictions["pred_masses"].map(bool)
    if "emitted" in predictions:
        observed = predictions["emitted"].map({True: True, False: False, "True": True, "False": False})
        if observed.isna().any() or not observed.eq(emitted).all():
            raise ValueError("prediction emission flags disagree with their residue masses")
    columns = [*ENTRY_KEYS, "pred_masses"]
    if "score" in predictions:
        predictions["score"] = pd.to_numeric(predictions["score"].replace("", np.nan), errors="raise")
        columns.append("score")
    aligned = references.merge(predictions[columns], on=ENTRY_KEYS, how="left", sort=False, validate="one_to_one")
    present = reference_keys.isin(prediction_keys)
    aligned["pred_masses"] = [
        masses if included else [] for masses, included in zip(aligned["pred_masses"], present, strict=True)
    ]
    assert aligned[ENTRY_KEYS].equals(references[ENTRY_KEYS].reset_index(drop=True))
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
