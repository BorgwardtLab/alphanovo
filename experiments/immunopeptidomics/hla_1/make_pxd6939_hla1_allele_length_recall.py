"""Allele attribution and facet layout for the PXD006939 HLA-I motif panels."""

import pandas as pd

from experiments.immunopeptidomics.shared.panel_style import best_grid


def allele_mask(frame: pd.DataFrame, binders: pd.DataFrame, allele: str, genotypes: dict[str, list[str]]) -> pd.Series:
    """Rows whose sample carries ``allele`` and whose reference peptide is predicted to bind it.

    ``frame`` carries ``sample`` and ``peptide_unmod``. ``binders`` is the
    ``(allele, peptide)`` membership table from ``materialize_hla1_gt_allele_binders``.
    Attribution can overlap between alleles and is aligned to the input frame.
    """
    peptides = set(binders.loc[binders["allele"] == allele, "peptide"])
    carrying = {s for s, genotype in genotypes.items() if allele in genotype}
    return frame["sample"].isin(carrying) & frame["peptide_unmod"].isin(peptides)


def locus_rows(alleles: list[str], max_cols: int) -> list[list[str]]:
    """Group A, B, then C alleles into contiguous rows, wrapping at ``max_cols``."""
    rows = []
    for locus in ("A", "B", "C"):
        members = [a for a in alleles if a.replace("HLA-", "").startswith(locus)]
        rows.extend(members[i : i + max_cols] for i in range(0, len(members), max_cols))
    return rows


def facet_rows(facets: list[str], layout: str, max_cols: int) -> list[list[str]]:
    """Arrange facets by locus or near-square, wrapping rather than shrinking cells.

    Raises
    ------
    ValueError
        On an unknown layout.
    """
    if layout == "locus":
        return locus_rows(facets, max_cols)
    if layout == "compact":
        step = min(best_grid(len(facets))[1], max_cols)
        return [facets[i : i + step] for i in range(0, len(facets), step)]
    raise ValueError(f"layout must be 'locus' or 'compact', got {layout!r}")
