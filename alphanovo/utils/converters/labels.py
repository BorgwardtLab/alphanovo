"""Label policy shared by spectrum-format converters."""

from enum import StrEnum

import pandas as pd

from alphanovo.peptides.masses import reference_residue_masses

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
    TypeError
        If modification names or sites are not strings.
    """
    if ConversionMode(mode) == ConversionMode.SPECTRA_ONLY:
        return precursors.assign(sequence="", mods="", mod_sites="", nAA=0)

    labels = precursors.reindex(columns=LABEL_COLUMNS[:3], fill_value="").fillna("")
    labels_checked: set[tuple[str, str, str]] = set()
    for index, (sequence, mods, sites) in enumerate(labels.itertuples(index=False, name=None)):
        context = f"Invalid peptide label in {source}, spectrum at index {index}"
        if not isinstance(sequence, str) or not sequence.strip():
            raise ValueError(f"{context}: a nonempty peptide label is required in labeled mode")
        if not isinstance(mods, str) or not isinstance(sites, str):
            raise TypeError(f"{context}: modification names and sites must be strings")
        label = (sequence, mods, sites)
        if label in labels_checked:
            continue
        try:
            reference_residue_masses(sequence, mods, sites)
        except ValueError as error:
            raise ValueError(f"{context}: sequence={sequence!r}, mods={mods!r}, sites={sites!r}: {error}") from error
        labels_checked.add(label)
    return precursors.assign(
        sequence=labels["sequence"],
        mods=labels["mods"],
        mod_sites=labels["mod_sites"],
        nAA=labels["sequence"].str.len().astype("int64"),
    )
