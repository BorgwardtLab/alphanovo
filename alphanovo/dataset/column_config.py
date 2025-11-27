from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnConfig:
    """Centralised definition of precursor/fragment column handling.

    The dataclass is *immutable* so it can be shared safely across the
    application. Helper methods return **copies** of the column lists so that
    callers can mutate them without affecting the global instance.
    """

    default_precursor: Sequence[str] = (
        "charge",
        "precursor_mz",
        "rt",
        "mods",
        "mod_sites",
        "sequence",
        "nAA",
        "spec_idx",
    )
    default_fragment: Sequence[str] = (
        "mz",
        "intensity",
        "type",
        "number",
        "position",
        "charge",
        "loss_type",
    )

    mandatory_precursor: Sequence[str] = (
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
    )

    sequence_coverage_col: str = "sequence_coverage"

    def build_precursor_columns(
        self,
        custom: list[str] | None = None,
        *,
        include_sequence_coverage: bool = False,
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
        """
        cols: list[str] = list(custom) if custom is not None else list(self.default_precursor)

        for mandatory in self.mandatory_precursor:
            if mandatory not in cols:
                cols.append(mandatory)

        if include_sequence_coverage and self.sequence_coverage_col not in cols:
            cols.append(self.sequence_coverage_col)

        return cols

    def build_fragment_columns(self, custom: list[str] | None = None) -> list[str]:
        """Return fragment column list, defaulting to *mz,intensity*."""
        return list(custom) if custom is not None else list(self.default_fragment)
