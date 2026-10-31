"""Label policy shared by spectrum-format converters."""

from collections.abc import Iterable
from enum import StrEnum

import pandas as pd
from loguru import logger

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
    def preserves_labels(self) -> bool:
        """Whether conversion preserves usable peptide labels.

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
        """Preserve usable labels, clearing absent or malformed annotations.

        Parameters
        ----------
        precursors : pandas.DataFrame
            Spectrum metadata with AlphaBase label columns.
        source : str
            Input path used in annotation warnings.

        Returns
        -------
        pandas.DataFrame
            Valid labels or empty label strings with zero residue counts.
            Spectra-only conversion also removes peptide-derived metadata.
        """
        if not self.preserves_labels:
            return precursors[self.input_columns(precursors.columns)].assign(sequence="", mods="", mod_sites="", nAA=0)

        labels = precursors.reindex(columns=["sequence", "mods", "mod_sites"], fill_value="").fillna("")
        labels = labels.map(lambda value: "" if isinstance(value, str) and not value.strip() else value)
        # Validate repeated annotations once, retaining their first spectrum position for warnings.
        labels_unique = labels.reset_index(drop=True).drop_duplicates()
        labels_invalid = []
        for label in labels_unique.itertuples():
            if not label.sequence and not label.mods and not label.mod_sites:
                continue
            try:
                peptide_annotations(label.sequence, label.mods, label.mod_sites)
            except ValueError as error:
                logger.warning(
                    "Clearing invalid peptide label in {}, spectrum at index {}: "
                    "sequence={!r}, mods={!r}, sites={!r}: {}",
                    source,
                    label.Index,
                    label.sequence,
                    label.mods,
                    label.mod_sites,
                    error,
                )
                labels_invalid.append((label.sequence, label.mods, label.mod_sites))
        if labels_invalid:
            labels.loc[pd.MultiIndex.from_frame(labels).isin(labels_invalid), :] = ""
        return precursors.assign(
            sequence=labels["sequence"],
            mods=labels["mods"],
            mod_sites=labels["mod_sites"],
            nAA=labels["sequence"].str.len().astype("int64"),
        )
