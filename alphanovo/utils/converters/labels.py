"""Label policy shared by spectrum-format converters."""

from enum import StrEnum

import pandas as pd

from alphanovo.constants import AMINO_ACIDS
from alphanovo.peptides.annotations import peptide_annotations

LABEL_COLUMNS = ("sequence", "mods", "mod_sites", "nAA")


class ConversionMode(StrEnum):
    """Whether conversion retains complete peptide labels or discards them."""

    SPECTRA_ONLY = "spectra-only"
    LABELED = "labeled"


def apply_label_mode(
    precursors: pd.DataFrame,
    *,
    source: str,
    mode: ConversionMode = ConversionMode.LABELED,
) -> pd.DataFrame:
    """Validate stored peptide annotations or discard every label.

    Parameters
    ----------
    precursors : pandas.DataFrame
        Spectrum metadata with AlphaBase label columns.
    source : str
        Input path used in annotation errors.
    mode : ConversionMode, optional
        Keep complete valid labels by default, or discard all annotations in
        ``spectra-only`` mode without inspecting their contents.

    Returns
    -------
    pandas.DataFrame
        Metadata with validated labels and residue counts, or empty label
        strings and zero residue counts.

    Raises
    ------
    ValueError
        If labeled conversion encounters a missing or invalid label.
    """
    if ConversionMode(mode) == ConversionMode.SPECTRA_ONLY:
        return precursors.assign(sequence="", mods="", mod_sites="", nAA=0)

    labels = precursors.reindex(columns=LABEL_COLUMNS[:3], fill_value="").fillna("")
    label_rows_unique = labels.reset_index(drop=True).drop_duplicates().itertuples(name=None)
    for index, sequence, mods, sites in label_rows_unique:
        try:
            _validate_label(sequence, mods, sites)
        except ValueError as error:
            context = f"Invalid peptide label in {source}, spectrum at index {index}"
            raise ValueError(f"{context}: sequence={sequence!r}, mods={mods!r}, sites={sites!r}: {error}") from error
    return precursors.assign(**labels, nAA=labels["sequence"].str.len().astype("int64"))


def _validate_label(sequence: str, mods: str, sites: str) -> None:
    """Validate backbone residues and annotation identities and sites."""
    if not sequence or any(aa not in AMINO_ACIDS for aa in sequence):
        raise ValueError(f"Unresolved reference residue sequence {sequence!r}")
    peptide_annotations(sequence, mods, sites)
