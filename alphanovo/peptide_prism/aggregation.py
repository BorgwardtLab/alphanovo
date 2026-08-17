"""Aggregate Peptide-PRISM matches into distinct-peptide counts.

The module filters peptide-spectrum matches, assigns repeated peptide sequences to
their highest-priority genomic annotation, and counts each sequence once.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from alphanovo.peptide_prism.parsing import load_identifications

CANONICAL_ANNOTATION = "CDS"
DARK_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("5′ UTR", ("UTR5",)),  # noqa: RUF001
    ("3′ UTR", ("UTR3",)),  # noqa: RUF001
    ("Off-frame", ("OffFrame",)),
    ("ncRNA", ("ncRNA",)),
    ("Intronic", ("Intronic", "CDSintoIntron", "OtherIntoIntron")),
    ("Intergenic", ("Intergenic",)),
)
VARIANT_ANNOTATIONS = ("Substitution", "Frameshift")


def partition_counts(
    identifications: pd.DataFrame,
    annotation_priority: Sequence[str],
) -> pd.DataFrame:
    """Assign each distinct sequence to its highest-priority annotation and count it.

    Parameters
    ----------
    identifications : pd.DataFrame
        Rows containing ``Sequence`` and normalized ``category`` columns.
    annotation_priority : Sequence[str]
        Highest-to-lowest annotation precedence for repeated sequences.

    Returns
    -------
    pd.DataFrame
        ``annotation`` and ``n_peptides`` columns sorted by descending count.
    """
    rank = {annotation: index for index, annotation in enumerate(annotation_priority)}
    ranked = identifications.copy()
    ranked["rank"] = ranked["category"].map(lambda category: rank.get(category, len(rank)))
    best = ranked.sort_values("rank", kind="stable").drop_duplicates("Sequence", keep="first")
    counts = best.groupby("category").size().reset_index(name="n_peptides")
    counts = counts.rename(columns={"category": "annotation"})
    return counts.sort_values("n_peptides", ascending=False, kind="stable").reset_index(drop=True)


def empirical_fdr_gate(psms: pd.DataFrame, fdr: float) -> pd.DataFrame:
    """Apply a cumulative target-decoy FDR cutoff within each annotation.

    Parameters
    ----------
    psms : pd.DataFrame
        Rows with ``Annotation``, ``Decoy``, ``Q``, and ``Sequence``.
    fdr : float
        Maximum cumulative decoy-to-target ratio at the retained cutoff.

    Returns
    -------
    pd.DataFrame
        Retained target rows with ``Sequence`` and normalized ``category``.
    """
    retained: list[pd.DataFrame] = []
    for annotation, group in psms.groupby("Annotation"):
        ranked = group[group["Decoy"].isin(("T", "D"))].sort_values("Q", kind="stable")
        if ranked.empty:
            continue
        is_decoy = ranked["Decoy"].to_numpy() == "D"
        cumulative_decoys = np.cumsum(is_decoy)
        cumulative_targets = np.cumsum(~is_decoy)
        empirical_fdr = cumulative_decoys / np.maximum(cumulative_targets, 1)
        valid_indices = np.flatnonzero(empirical_fdr <= fdr)
        if valid_indices.size == 0:
            continue
        keep = ranked.iloc[: valid_indices[-1] + 1]
        keep = keep[keep["Decoy"] == "T"].copy()
        keep["category"] = annotation
        retained.append(keep[["Sequence", "category"]])
    if not retained:
        return pd.DataFrame(columns=["Sequence", "category"])
    return pd.concat(retained, ignore_index=True)


def aggregate(
    prism_output: Path,
    annotation_priority: Sequence[str],
    q: float,
    empirical_fdr: float | None = None,
) -> pd.DataFrame:
    """Aggregate Peptide-PRISM per-PSM files into distinct-peptide counts.

    Parameters
    ----------
    prism_output : Path
        Directory containing one Peptide-PRISM run's ``*.pep.csv.gz`` files.
    annotation_priority : Sequence[str]
        Highest-to-lowest annotation precedence for repeated sequences.
    q : float
        Per-PSM q-value threshold used when ``empirical_fdr`` is ``None``.
    empirical_fdr : float or None
        Per-annotation target-decoy cutoff. When set, this replaces the q-value
        filter.

    Returns
    -------
    pd.DataFrame
        ``annotation`` and ``n_peptides`` columns.

    Raises
    ------
    FileNotFoundError
        If ``prism_output`` contains no per-PSM files.
    """
    peptide_files = sorted(prism_output.glob("*.pep.csv.gz"))
    if not peptide_files:
        raise FileNotFoundError(f"No *.pep.csv.gz under {prism_output}")
    if empirical_fdr is None:
        frames = [load_identifications(pd.read_csv(path), q=q)[["Sequence", "category"]] for path in peptide_files]
        identifications = pd.concat(frames, ignore_index=True)
    else:
        columns = ["Annotation", "Decoy", "Q", "Sequence"]
        psms = pd.concat(
            [pd.read_csv(path, usecols=columns) for path in peptide_files],
            ignore_index=True,
        )
        identifications = empirical_fdr_gate(
            psms[psms["Annotation"] != "Unknown"],
            fdr=empirical_fdr,
        )
    return partition_counts(identifications, annotation_priority=annotation_priority)


@dataclass
class DarkProteomeBreakdown:
    """Grouped canonical, non-canonical, and coding-variant peptide counts."""

    canonical: int
    groups: list[tuple[str, int]]
    variant: int = 0
    per_annotation: dict[str, int] = field(default_factory=dict)

    @property
    def non_canonical(self) -> int:
        """Return the total distinct non-canonical, non-variant peptides."""
        return sum(count for _, count in self.groups)

    @property
    def total(self) -> int:
        """Return all distinct canonical, non-canonical, and variant peptides."""
        return self.canonical + self.non_canonical + self.variant


def build_breakdown(counts: pd.DataFrame) -> DarkProteomeBreakdown:
    """Group standard genomic annotations for dark-proteome reporting.

    Parameters
    ----------
    counts : pd.DataFrame
        Per-annotation output from :func:`aggregate`.

    Returns
    -------
    DarkProteomeBreakdown
        Canonical, grouped non-canonical, and coding-variant counts.
    """
    per_annotation = dict(zip(counts["annotation"], counts["n_peptides"], strict=True))
    canonical = int(per_annotation.get(CANONICAL_ANNOTATION, 0))
    groups = [
        (label, int(sum(per_annotation.get(annotation, 0) for annotation in annotations)))
        for label, annotations in DARK_GROUPS
    ]
    variant = int(sum(per_annotation.get(annotation, 0) for annotation in VARIANT_ANNOTATIONS))
    return DarkProteomeBreakdown(
        canonical=canonical,
        groups=groups,
        variant=variant,
        per_annotation=per_annotation,
    )
