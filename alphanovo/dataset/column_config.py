import warnings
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
    def resolve_precursor_mz_column(
        cls, available_columns: Collection[str], *, source: str | Path = "spectral library"
    ) -> str:
        """Select the reported precursor m/z once for a spectral library or Arrow shard.

        AlphaBase's raw-spectrum annotation adds the optional ``precursor_mz_observed``
        column. A library's ``precursor_mz`` can be reported or peptide-derived.
        See `AlphaBase v1.10.2 <https://github.com/MannLabs/alphabase/blob/d3deb8886d15e51021a8d3610369d30f6db1b70c/alphabase/spectral_library/annotate.py#L97-L110>`_.
        """
        if "precursor_mz_observed" in available_columns:
            return "precursor_mz_observed"
        if "precursor_mz" in available_columns:
            warnings.warn(
                f"{source}: precursor_mz_observed is absent. Using precursor_mz as the model input. "
                "Verify that it contains the acquisition-reported m/z.",
                UserWarning,
                stacklevel=2,
            )
            return "precursor_mz"
        raise ValueError(f"{source}: expected precursor_mz_observed or precursor_mz for the model input.")
