from collections.abc import Sequence

from alphanovo.utils.isolation_windows import ISOLATION_WINDOW_COLUMNS


class ColumnConfig:
    """Centralised definition of precursor/fragment column handling.

    This class provides class methods for building column lists. All column
    definitions are class variables, so no instance is needed. Helper methods
    return **copies** of the column lists so that callers can mutate them
    without affecting the class defaults.
    """

    default_precursor: Sequence[str] = (
        "charge",
        "precursor_mz",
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
    context_metadata_columns: Sequence[str] = (
        "metadata_project_name",
        "metadata_partition_name",
        "metadata_raw_name",
    )

    isolation_window_columns: Sequence[str] = ISOLATION_WINDOW_COLUMNS

    @classmethod
    def validate_isolation_window_column_selection(cls, columns: Sequence[str]) -> None:
        requested = set(columns) & set(cls.isolation_window_columns)
        if requested and requested != set(cls.isolation_window_columns):
            raise ValueError(
                f"Isolation-window metadata columns must be requested together: {list(cls.isolation_window_columns)}"
            )

    @classmethod
    def append_isolation_window_columns_if_available(
        cls,
        columns: list[str],
        available_columns: set[str],
    ) -> list[str]:
        present = available_columns & set(cls.isolation_window_columns)
        if not present:
            return columns
        if present != set(cls.isolation_window_columns):
            raise ValueError(
                f"Isolation-window metadata columns must be present together: {list(cls.isolation_window_columns)}"
            )

        result = list(columns)
        for col in cls.isolation_window_columns:
            if col not in result:
                result.append(col)
        return result

    @classmethod
    def build_precursor_columns(
        cls,
        custom: list[str] | None = None,
        *,
        precursor_mz_column: str | None = None,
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
        precursor_mz_column
            Precursor m/z source column to ensure is present, as returned by
            :meth:`resolve_precursor_mz_column`. ``None`` keeps the defaults.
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
        cls.validate_isolation_window_column_selection(cols)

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

        if precursor_mz_column is not None and precursor_mz_column not in cols:
            cols.append(precursor_mz_column)

        return cols

    @classmethod
    def build_fragment_columns(cls, custom: list[str] | None = None) -> list[str]:
        """Return fragment column list, defaulting to *mz,intensity*."""
        return list(custom) if custom is not None else list(cls.default_fragment)

    @classmethod
    def resolve_precursor_mz_column(cls, available_columns: Sequence[str]) -> str:
        """Return the precursor m/z column to feed the model.

        Uses the observed precursor m/z when the data provides it, otherwise
        falls back to the theoretical ``precursor_mz``.
        """
        return "precursor_mz_observed" if "precursor_mz_observed" in available_columns else "precursor_mz"
