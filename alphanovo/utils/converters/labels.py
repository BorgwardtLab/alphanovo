"""Label policy shared by spectrum-format converters."""

from collections.abc import Iterable
from enum import StrEnum

import pandas as pd

from alphanovo.peptides.annotations import peptide_annotations

LABEL_COLUMNS = ("sequence", "mods", "mod_sites", "nAA")
PEPTIDE_METADATA_COLUMNS = frozenset(
    {
        "proteins",
        "genes",
        "mod_seq_hash",
        "mod_seq_charge_hash",
        "sequence_coverage",
        "sequence_gini",
        "normalized_count",
        "mass_accuracy",
        "pif",
        "sequence_with_bags",
        "score",
        "beam_rank",
    }
)


class ConversionMode(StrEnum):
    """Control source-column selection and peptide-label handling."""

    SPECTRA_ONLY = "spectra-only"
    LABELED = "labeled"

    @property
    def labels_required(self) -> bool:
        """Whether every spectrum must have a valid peptide label.

        Returns
        -------
        bool
            True for labeled conversion.
        """
        return self == ConversionMode.LABELED

    def input_columns(self, columns: Iterable[str]) -> list[str]:
        """Select source columns in their original order.

        Parameters
        ----------
        columns : Iterable[str]
            Available source column names.

        Returns
        -------
        list[str]
            Source columns retained by this conversion mode.
        """
        match self:
            case ConversionMode.LABELED:
                return list(columns)
            case ConversionMode.SPECTRA_ONLY:
                return [
                    column
                    for column in columns
                    if column not in LABEL_COLUMNS and column not in PEPTIDE_METADATA_COLUMNS
                ]

    def apply_labels(self, precursors: pd.DataFrame, *, source: str) -> pd.DataFrame:
        """Validate peptide labels or discard their annotations and metadata.

        Parameters
        ----------
        precursors : pandas.DataFrame
            Spectrum metadata with AlphaBase label columns.
        source : str
            Input path used in annotation errors.

        Returns
        -------
        pandas.DataFrame
            Validated labels, or empty label strings and zero residue counts
            with peptide-derived metadata removed.

        Raises
        ------
        ValueError
            If required labels are missing or invalid.
        """
        if not self.labels_required:
            return precursors[self.input_columns(precursors.columns)].assign(sequence="", mods="", mod_sites="", nAA=0)

        labels = precursors.reindex(columns=["sequence", "mods", "mod_sites"], fill_value="").fillna("")
        # Validate each annotation once, retaining its first spectrum position for errors.
        labels_unique = labels.reset_index(drop=True).drop_duplicates()
        for label in labels_unique.itertuples():
            try:
                peptide_annotations(label.sequence, label.mods, label.mod_sites)
            except ValueError as error:
                raise ValueError(
                    f"Invalid peptide label in {source}, spectrum at index {label.Index}: "
                    f"sequence={label.sequence!r}, mods={label.mods!r}, sites={label.mod_sites!r}: {error}"
                ) from error
        return precursors.assign(
            sequence=labels["sequence"],
            mods=labels["mods"],
            mod_sites=labels["mod_sites"],
            nAA=labels["sequence"].str.len().astype("int64"),
        )
