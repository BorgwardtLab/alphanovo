from collections.abc import Collection, Sequence
from pathlib import Path


class ColumnConfig:
    """Centralised definition of precursor/fragment column handling.

    This class provides class methods for building column lists. All column
    definitions are class variables, so no instance is needed. Helper methods
    return **copies** of the column lists so that callers can mutate them
    without affecting the class defaults.
    """

    default_precursor: Sequence[str] = (
        "charge",
        "precursor_mz_observed",
        "rt",
        "rt_norm",
        "mods",
        "mod_sites",
        "sequence",
        "nAA",
        "spec_idx",
    )
    default_fragment: Sequence[str] = (
        "mz",
        "intensity",
    )

    mandatory_precursor: Sequence[str] = (
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
    )

    sequence_coverage_col: str = "sequence_coverage"
    precursor_mz_observed_col: str = "precursor_mz_observed"
    context_metadata_columns: Sequence[str] = (
        "metadata_project_name",
        "metadata_partition_name",
        "metadata_raw_name",
    )

    @classmethod
    def build_precursor_columns(
        cls,
        custom: list[str] | None = None,
        *,
        include_sequence_coverage: bool = False,
        include_context_metadata: bool = False,
        include_fragment_indices: bool = True,
    ) -> list[str]:
        """Return a new list of precursor columns.

        Parameters
        ----------
        custom
            Custom column list supplied by the user. If *None*, the
            ``default_precursor`` list is used.
        include_sequence_coverage
            Whether to ensure the *sequence_coverage* column is present. This
            is handy when ``min_sequence_coverage`` filtering is applied.
        include_context_metadata
            Whether to append the three ``context_metadata_columns``
            (``metadata_project_name``, ``metadata_partition_name``,
            ``metadata_raw_name``) when *True*.
        include_fragment_indices
            Whether to append ``flat_frag_start_idx`` / ``flat_frag_stop_idx``.
            Materialized datasets with embedded spectra don't need them.
        """
        cols: list[str] = list(custom) if custom is not None else list(cls.default_precursor)

        if include_fragment_indices:
            for mandatory in cls.mandatory_precursor:
                if mandatory not in cols:
                    cols.append(mandatory)

        if include_sequence_coverage and cls.sequence_coverage_col not in cols:
            cols.append(cls.sequence_coverage_col)

        if include_context_metadata:
            for col in cls.context_metadata_columns:
                if col not in cols:
                    cols.append(col)

        return cols

    @classmethod
    def build_fragment_columns(cls, custom: list[str] | None = None) -> list[str]:
        """Return fragment column list, defaulting to *mz,intensity*."""
        return list(custom) if custom is not None else list(cls.default_fragment)

    @classmethod
    def require_precursor_mz_observed(cls, available_columns: Collection[str], *, source: str | Path) -> None:
        """Require the acquisition-reported precursor m/z of a spectral library or Arrow shard.

        ``precursor_mz_observed`` holds the m/z reported by the acquisition and is the
        only precursor m/z read for model inputs, MGF export and preprocessing.
        ``precursor_mz`` holds the m/z of a search-engine PSM and is never a
        substitute.

        Raises
        ------
        ValueError
            If ``precursor_mz_observed`` is absent.
        """
        if cls.precursor_mz_observed_col not in available_columns:
            raise ValueError(
                f"{source}: {cls.precursor_mz_observed_col} is required and holds the acquisition-reported "
                "precursor m/z. precursor_mz holds the m/z of a search-engine PSM and is not used in its place."
            )
