"""Anchor-bag representation for de novo peptide sequences with partial fragment coverage.

A residue is "resolved" (order known) only if BOTH adjacent bonds are observed:
- Observing bond i gives mass(0..i) and mass(i+1..n-1), but NOT order within
- Residue[i] resolved iff bond[i-1] AND bond[i] both observed
- Edge: Residue[0] needs only bond[0]; Residue[n-1] needs only bond[n-2]

Example: PEPTIDE with bonds 0,1,4,5 observed (b1,b2,y2,y1)
- P (pos 0): bond 0 ✓ → resolved
- E (pos 1): bonds 0,1 ✓ → resolved
- P (pos 2): bonds 1,2 → bond 2 missing → unresolved
- T (pos 3): bonds 2,3 → both missing → unresolved
- I (pos 4): bonds 3,4 → bond 3 missing → unresolved
- D (pos 5): bonds 4,5 ✓ → resolved
- E (pos 6): bond 5 ✓ → resolved
Result: ['P', 'E', Counter({P:1,T:1,I:1}), 'D', 'E']
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from alphabase.spectral_library.flat import SpecLibFlat


@dataclass
class AnchorBagSequence:
    """Hybrid representation of a peptide with partial order.

    Attributes:
        elements: List of resolved single AAs (str) or unresolved bags (Counter)
        original_sequence: The predicted/ground-truth sequence string
        bond_coverage: Boolean array of length nAA-1, True if bond observed
        resolved_mask: Boolean array of length nAA, True if residue resolved
    """

    elements: list[str | Counter]
    original_sequence: str
    bond_coverage: np.ndarray  # shape (nAA-1,), True if bond i observed
    resolved_mask: np.ndarray  # shape (nAA,), True if residue i resolved

    # Derived attributes
    anchor_ranges: list[tuple[int, int]] = field(default_factory=list)
    bag_ranges: list[tuple[int, int]] = field(default_factory=list)

    @property
    def n_resolved(self) -> int:
        """Number of resolved (ordered) residues."""
        return int(self.resolved_mask.sum())

    @property
    def n_unresolved(self) -> int:
        """Number of unresolved residues (in bags)."""
        return len(self.original_sequence) - self.n_resolved

    @property
    def n_bags(self) -> int:
        """Number of bag segments."""
        return sum(1 for e in self.elements if isinstance(e, Counter))

    @property
    def resolution_ratio(self) -> float:
        """Fraction of residues that are resolved."""
        if len(self.original_sequence) == 0:
            return 0.0
        return self.n_resolved / len(self.original_sequence)

    @property
    def bond_coverage_ratio(self) -> float:
        """Fraction of bonds that are observed."""
        if len(self.bond_coverage) == 0:
            return 0.0
        return float(self.bond_coverage.mean())

    def to_string(self, bag_format: str = "brackets") -> str:
        """Format as human-readable string.

        Args:
            bag_format: "brackets" for [IPT], "braces" for {IPT}, "parens" for (IPT)
        """
        left, right = {"brackets": "[]", "braces": "{}", "parens": "()"}[bag_format]
        parts = []
        for e in self.elements:
            if isinstance(e, str):
                parts.append(e)
            else:
                bag_str = "".join(sorted(e.elements()))
                parts.append(f"{left}{bag_str}{right}")
        return "".join(parts)

    def __repr__(self) -> str:
        return f"AnchorBagSequence({self.to_string()}, resolution={self.resolution_ratio:.1%})"


def bond_coverage_from_dense(
    fragment_intensity_df: pd.DataFrame,
    frag_start_idx: int,
    frag_stop_idx: int,
    intensity_threshold: float = 0.0,
) -> np.ndarray:
    """Extract bond coverage from alphabase dense fragment intensity matrix.

    In the dense matrix:
    - Each row corresponds to a cleavage position (bond)
    - Columns are fragment types (b_z1, b_z2, y_z1, y_z2, etc.)
    - Non-zero intensity means that bond was observed

    Args:
        fragment_intensity_df: Dense intensity matrix from add_dense_lib
        frag_start_idx: Start index in dense matrix for this precursor
        frag_stop_idx: Stop index in dense matrix for this precursor
        intensity_threshold: Minimum intensity to consider as "observed"

    Returns:
        Boolean array of shape (n_bonds,) where n_bonds = nAA - 1
    """
    frag_matrix = fragment_intensity_df.iloc[frag_start_idx:frag_stop_idx].to_numpy()
    # A bond is observed if ANY fragment type has intensity > threshold
    return (frag_matrix > intensity_threshold).any(axis=1)


def bond_coverage_from_flat(
    fragment_df: pd.DataFrame,
    flat_frag_start_idx: int,
    flat_frag_stop_idx: int,
    n_aa: int,
) -> np.ndarray:
    """Extract bond coverage from alphabase flat fragment DataFrame.

    In the flat format:
    - Each row is an annotated peak
    - 'position' column gives the bond position (0-indexed)
    - 'type' == 255 means unmatched peak

    Args:
        fragment_df: Flat fragment DataFrame with 'position' and 'type' columns
        flat_frag_start_idx: Start index for this precursor's fragments
        flat_frag_stop_idx: Stop index for this precursor's fragments
        n_aa: Sequence length

    Returns:
        Boolean array of shape (n_aa-1,)
    """
    frags = fragment_df.iloc[flat_frag_start_idx:flat_frag_stop_idx]

    # Filter to matched peaks only (type != 255 = UNANNOTATED)
    matched = frags[frags["type"] != 255]

    # Get unique observed positions
    observed_positions = set(matched["position"].dropna().astype(int).values)

    # Build coverage array
    bond_coverage = np.zeros(n_aa - 1, dtype=bool)
    for pos in observed_positions:
        if 0 <= pos < n_aa - 1:
            bond_coverage[pos] = True

    return bond_coverage


def resolved_mask_from_bonds(bond_coverage: np.ndarray) -> np.ndarray:
    """Compute which residues are resolved given bond coverage.

    A residue at position i is resolved only if BOTH adjacent bonds are observed:
    - Residue[0]: needs bond[0] only (N-terminus)
    - Residue[n-1]: needs bond[n-2] only (C-terminus)
    - Residue[i] (0 < i < n-1): needs bond[i-1] AND bond[i]

    Args:
        bond_coverage: Boolean array of shape (nAA-1,)

    Returns:
        Boolean array of shape (nAA,) where True = resolved
    """
    n_bonds = len(bond_coverage)
    n_aa = n_bonds + 1

    if n_aa == 0:
        return np.array([], dtype=bool)
    if n_aa == 1:
        return np.array([True], dtype=bool)  # Single AA is always resolved

    resolved = np.zeros(n_aa, dtype=bool)

    # N-terminus: only needs bond 0
    resolved[0] = bond_coverage[0]

    # C-terminus: only needs bond n-2
    resolved[n_aa - 1] = bond_coverage[n_bonds - 1]

    # Internal residues: need both adjacent bonds
    for i in range(1, n_aa - 1):
        resolved[i] = bond_coverage[i - 1] and bond_coverage[i]

    return resolved


def build_anchor_bag(
    sequence: str, resolved_mask: np.ndarray, bond_coverage: np.ndarray | None = None
) -> list[str | Counter]:
    """Build anchor-bag representation from sequence, resolved mask, and bond coverage.

    Groups resolved residues as individual chars (anchors).
    Unresolved residues become Counter objects (bags), but observed bonds
    within unresolved regions act as bag boundaries.

    Args:
        sequence: Peptide sequence string
        resolved_mask: Boolean array of shape (nAA,)
        bond_coverage: Boolean array of shape (nAA-1,), optional.
                      If provided, observed bonds split unresolved regions into separate bags.

    Returns:
        List of str (resolved) or Counter (unresolved bags)
    """
    if len(sequence) == 0:
        return []

    if len(sequence) != len(resolved_mask):
        raise ValueError(f"Sequence length {len(sequence)} != mask length {len(resolved_mask)}")

    elements: list[str | Counter] = []
    i = 0
    n_aa = len(sequence)

    while i < n_aa:
        if resolved_mask[i]:
            # Resolved residue - add as single char
            elements.append(sequence[i])
            i += 1
        else:
            # Start of unresolved region
            # Collect residues until we hit a resolved residue OR an observed bond
            bag_start = i
            while i < n_aa and not resolved_mask[i]:
                # Check if there's an observed bond AFTER this residue that should split the bag
                # Bond i is between residue i and i+1
                if bond_coverage is not None and i < n_aa - 1 and bond_coverage[i]:
                    # Observed bond after residue i - end this bag here (include residue i)
                    i += 1
                    break
                i += 1
            # Create bag from this segment
            bag_residues = sequence[bag_start:i]
            elements.append(Counter(bag_residues))

    return elements


def compute_ranges(resolved_mask: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Compute anchor and bag ranges from resolved mask.

    Returns:
        Tuple of (anchor_ranges, bag_ranges) where each is list of (start, end) tuples
    """
    anchor_ranges = []
    bag_ranges = []

    if len(resolved_mask) == 0:
        return anchor_ranges, bag_ranges

    i = 0
    n_aa = len(resolved_mask)

    while i < n_aa:
        if resolved_mask[i]:
            # Anchor segment
            start = i
            while i < n_aa and resolved_mask[i]:
                i += 1
            anchor_ranges.append((start, i))
        else:
            # Bag segment
            start = i
            while i < n_aa and not resolved_mask[i]:
                i += 1
            bag_ranges.append((start, i))

    return anchor_ranges, bag_ranges


def compute_anchor_bag_from_dense(
    sequence: str,
    fragment_intensity_df: pd.DataFrame,
    frag_start_idx: int,
    frag_stop_idx: int,
    intensity_threshold: float = 0.0,
) -> AnchorBagSequence:
    """Compute anchor-bag representation using dense fragment matrix.

    This is the recommended method when add_dense_lib has already been run.

    Args:
        sequence: Peptide sequence
        fragment_intensity_df: Dense intensity matrix from SpecLibFlat
        frag_start_idx: Start index in dense matrix
        frag_stop_idx: Stop index in dense matrix
        intensity_threshold: Minimum intensity to count as observed

    Returns:
        AnchorBagSequence with resolved/unresolved segments
    """
    n_aa = len(sequence)

    if n_aa == 0:
        return AnchorBagSequence(
            elements=[],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([], dtype=bool),
        )

    if n_aa == 1:
        return AnchorBagSequence(
            elements=[sequence],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([True], dtype=bool),
        )

    bonds = bond_coverage_from_dense(fragment_intensity_df, frag_start_idx, frag_stop_idx, intensity_threshold)
    resolved_mask = resolved_mask_from_bonds(bonds)
    elements = build_anchor_bag(sequence, resolved_mask, bonds)
    anchor_ranges, bag_ranges = compute_ranges(resolved_mask)

    return AnchorBagSequence(
        elements=elements,
        original_sequence=sequence,
        bond_coverage=bonds,
        resolved_mask=resolved_mask,
        anchor_ranges=anchor_ranges,
        bag_ranges=bag_ranges,
    )


def compute_anchor_bag_from_flat(
    sequence: str,
    fragment_df: pd.DataFrame,
    flat_frag_start_idx: int,
    flat_frag_stop_idx: int,
) -> AnchorBagSequence:
    """Compute anchor-bag representation using flat fragment DataFrame.

    Use this when you have annotated fragment_df but haven't run add_dense_lib.

    Args:
        sequence: Peptide sequence
        fragment_df: Flat fragment DataFrame with 'position' and 'type' columns
        flat_frag_start_idx: Start index for this precursor
        flat_frag_stop_idx: Stop index for this precursor

    Returns:
        AnchorBagSequence with resolved/unresolved segments
    """
    n_aa = len(sequence)

    if n_aa == 0:
        return AnchorBagSequence(
            elements=[],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([], dtype=bool),
        )

    if n_aa == 1:
        return AnchorBagSequence(
            elements=[sequence],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([True], dtype=bool),
        )

    bonds = bond_coverage_from_flat(fragment_df, flat_frag_start_idx, flat_frag_stop_idx, n_aa)
    resolved_mask = resolved_mask_from_bonds(bonds)
    elements = build_anchor_bag(sequence, resolved_mask, bonds)
    anchor_ranges, bag_ranges = compute_ranges(resolved_mask)

    return AnchorBagSequence(
        elements=elements,
        original_sequence=sequence,
        bond_coverage=bonds,
        resolved_mask=resolved_mask,
        anchor_ranges=anchor_ranges,
        bag_ranges=bag_ranges,
    )


def compute_anchor_bag_for_library(
    speclib: SpecLibFlat,
    *,
    use_dense: bool = True,
    intensity_threshold: float = 0.0,
) -> list[AnchorBagSequence]:
    """Compute anchor-bag for all precursors in a spectral library.

    Args:
        speclib: SpecLibFlat with fragment annotations
        use_dense: If True, use dense matrices; if False, use flat fragment_df
        intensity_threshold: Minimum intensity threshold (dense mode only)

    Returns:
        List of AnchorBagSequence, one per precursor
    """
    results = []
    precursor_df = speclib.precursor_df

    for _, row in precursor_df.iterrows():
        sequence = row["sequence"]
        # Handle bytes (from HDF serialization)
        if isinstance(sequence, bytes):
            sequence = sequence.decode()

        if use_dense:
            if not hasattr(speclib, "_fragment_intensity_df") or speclib._fragment_intensity_df is None:
                raise ValueError("Dense matrices not available. Run add_dense_lib first or use use_dense=False")

            result = compute_anchor_bag_from_dense(
                sequence=sequence,
                fragment_intensity_df=speclib._fragment_intensity_df,
                frag_start_idx=int(row["frag_start_idx"]),
                frag_stop_idx=int(row["frag_stop_idx"]),
                intensity_threshold=intensity_threshold,
            )
        else:
            result = compute_anchor_bag_from_flat(
                sequence=sequence,
                fragment_df=speclib.fragment_df,
                flat_frag_start_idx=int(row["flat_frag_start_idx"]),
                flat_frag_stop_idx=int(row["flat_frag_stop_idx"]),
            )

        results.append(result)

    return results


# Convenience functions for analysis


def summarize_anchor_bag_stats(anchor_bags: list[AnchorBagSequence]) -> dict:
    """Compute summary statistics for a list of anchor-bag sequences.

    Returns:
        Dict with mean/median/std for resolution ratio, bag count, etc.
    """
    if not anchor_bags:
        return {}

    resolution_ratios = [ab.resolution_ratio for ab in anchor_bags]
    n_bags = [ab.n_bags for ab in anchor_bags]
    n_resolved = [ab.n_resolved for ab in anchor_bags]
    n_unresolved = [ab.n_unresolved for ab in anchor_bags]
    bond_coverage_ratios = [ab.bond_coverage_ratio for ab in anchor_bags]

    return {
        "n_sequences": len(anchor_bags),
        "resolution_ratio_mean": np.mean(resolution_ratios),
        "resolution_ratio_median": np.median(resolution_ratios),
        "resolution_ratio_std": np.std(resolution_ratios),
        "bond_coverage_mean": np.mean(bond_coverage_ratios),
        "n_bags_mean": np.mean(n_bags),
        "n_bags_max": max(n_bags),
        "fully_resolved_count": sum(1 for r in resolution_ratios if r == 1.0),
        "fully_unresolved_count": sum(1 for r in resolution_ratios if r == 0.0),
        "total_resolved_residues": sum(n_resolved),
        "total_unresolved_residues": sum(n_unresolved),
    }
