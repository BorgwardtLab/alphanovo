"""Original spectrum identity shared by conversion, inference and scoring."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

SPECTRUM_IDENTITY = ["source_file", "source_spectrum_id"]


def mgf_identity(params: dict, path: Path) -> dict[str, str]:
    """Read explicit source metadata or the original SCANS/TITLE identifier.

    Parameters
    ----------
    params : dict
        Lowercase per-spectrum MGF headers.
    path : pathlib.Path
        Input path whose name identifies the source when no source is declared.

    Returns
    -------
    dict[str, str]
        Original source pair. Sparse, opaque and zero-padded IDs remain strings.
    """
    identifier = next((str(params[key]) for key in ("source_spectrum_id", "scans", "title") if key in params), "")
    source = str(params["source_file"]) if "source_file" in params else path.name
    if not source.strip() or not identifier.strip():
        raise ValueError(f"{path}: every spectrum requires an original source and SCANS or TITLE identity")
    return dict(zip(SPECTRUM_IDENTITY, (source, identifier), strict=True))


def validate_spectrum_identity(frame: pd.DataFrame, *, where: str, require_unique: bool = True) -> None:
    """Require nonempty string source pairs, optionally allowing repeated spectra.

    Parameters
    ----------
    frame : pandas.DataFrame
        Spectrum entries with both source identity columns.
    where : str
        Source context included in validation errors.
    require_unique : bool
        Require one entry per spectrum. Labeled references may contain repeated
        spectra with identical or distinct peptide assignments.
    """
    if missing := set(SPECTRUM_IDENTITY) - set(frame):
        raise ValueError(f"{where}: missing original spectrum identity fields: {sorted(missing)}")
    for column in SPECTRUM_IDENTITY:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{where}: {column} requires nonempty string identities")
    if require_unique and frame.duplicated(SPECTRUM_IDENTITY).any():
        raise ValueError(f"{where}: duplicate spectrum identities")


def iter_mgf_metadata(path: Path) -> Iterator[dict[str, str]]:
    """Stream MGF headers without decoding unused fragment peaks.

    Parameters
    ----------
    path : pathlib.Path
        MGF whose complete spectrum headers are required for cohort scoring.

    Yields
    ------
    dict[str, str]
        Original header values with lowercase field names, in spectrum order.
    """
    params: dict[str, str] | None = None
    with path.open() as handle:
        for line in handle:
            text = line.rstrip("\r\n")
            if text == "BEGIN IONS":
                params = {}
            elif text == "END IONS":
                assert params is not None
                yield params
                params = None
            elif params is not None and "=" in text:
                key, _, value = text.partition("=")
                params[key.lower()] = value
    if params is not None:
        raise ValueError(f"{path}: incomplete MGF spectrum")
