"""Anchor-bag representation for de novo peptide sequences with partial fragment coverage.

Note: "bond" and "cleavage site" are used synonymously throughout this module,
referring to the peptide bond position between adjacent amino acids.

A residue is "resolved" (order known) only if BOTH adjacent bonds are observed:
- Observing bond i gives mass(0..i) and mass(i+1..n-1), but NOT order within
- Residue[i] resolved iff bond[i-1] AND bond[i] both observed
- Edge: Residue[0] needs only bond[0]; Residue[n-1] needs only bond[n-2]

Example: PEPTIDE with bonds 0,1,4,5 observed (via b1,b2,y2,y1 ions)
- P (pos 0): bond 0 ✓ → resolved
- E (pos 1): bonds 0,1 ✓ → resolved
- P (pos 2): bonds 1,2 → bond 2 missing → unresolved
- T (pos 3): bonds 2,3 → both missing → unresolved
- I (pos 4): bonds 3,4 → bond 3 missing → unresolved
- D (pos 5): bonds 4,5 ✓ → resolved
- E (pos 6): bond 5 ✓ → resolved
Result: ['P', 'E', Counter({P:1,T:1,I:1}), 'D', 'E']
"""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class PartiallyResolvedSequence:
    """Hybrid representation of a peptide with partial order.

    Attributes:
        elements: List of resolved single AAs (str) or unresolved bags (Counter)
        original_sequence: The predicted/ground-truth sequence string
        bond_coverage: Boolean array of length nAA-1, True if cleavage site observed
        resolved_mask: Boolean array of length nAA, True if residue resolved
    """

    elements: list[str | Counter]
    original_sequence: str
    bond_coverage: np.ndarray  # shape (nAA-1,), True if cleavage site i observed
    resolved_mask: np.ndarray  # shape (nAA,), True if residue i resolved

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
        """Fraction of cleavage sites that are observed."""
        if len(self.bond_coverage) == 0:
            return 0.0
        return float(self.bond_coverage.mean())

    def to_string(self) -> str:
        """Format as human-readable string with bags in brackets, e.g. 'PE[IPT]DE'."""
        return "".join(e if isinstance(e, str) else _format_bag(e.elements()) for e in self.elements)

    def __repr__(self) -> str:
        return f"PartiallyResolvedSequence({self.to_string()}, resolution={self.resolution_ratio:.1%})"


def resolved_mask_from_bonds(bond_coverage: np.ndarray) -> np.ndarray:
    """Compute which residues are resolved given cleavage site coverage.

    A residue at position i is resolved only if BOTH adjacent cleavage sites are observed:
    - Residue[0]: needs site[0] only (N-terminus)
    - Residue[n-1]: needs site[n-2] only (C-terminus)
    - Residue[i] (0 < i < n-1): needs site[i-1] AND site[i]

    Args:
        bond_coverage: Boolean array of shape (nAA-1,), True if cleavage site observed

    Returns:
        Boolean array of shape (nAA,) where True = resolved
    """
    n_sites = len(bond_coverage)
    n_aa = n_sites + 1

    if n_aa == 1:
        return np.array([True], dtype=bool)  # Single AA is always resolved

    resolved = np.zeros(n_aa, dtype=bool)
    resolved[0] = bond_coverage[0]  # N-terminus: only needs site 0
    resolved[-1] = bond_coverage[-1]  # C-terminus: only needs last site
    resolved[1:-1] = bond_coverage[:-1] & bond_coverage[1:]  # Internal: need both adjacent

    return resolved


def _iter_bond_segments(sequence: str, bond_coverage: np.ndarray) -> Iterator[str]:
    """Yield the residues between consecutive observed cleavage sites."""
    start = 0
    for stop, covered in enumerate(bond_coverage, 1):
        if covered:
            yield sequence[start:stop]
            start = stop
    yield sequence[start:]


def _format_bag(residues: Iterable[str]) -> str:
    return f"[{''.join(sorted(residues))}]"


def build_anchor_bag(
    sequence: str, resolved_mask: np.ndarray, bond_coverage: np.ndarray | None = None
) -> list[str | Counter]:
    """Build anchor-bag representation from sequence, resolved mask, and cleavage coverage.

    Groups resolved residues as individual chars (anchors).
    Unresolved residues become Counter objects (bags), but observed cleavage sites
    within unresolved regions act as bag boundaries.

    Args:
        sequence: Peptide sequence string
        resolved_mask: Boolean array of shape (nAA,)
        bond_coverage: Boolean array of shape (nAA-1,), optional.
                      If provided, observed cleavage sites split unresolved regions into separate bags.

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
            # Collect residues until we hit a resolved residue OR an observed cleavage site
            bag_start = i
            while i < n_aa and not resolved_mask[i]:
                # Check if there's an observed cleavage site AFTER this residue that should split the bag
                # Site i is between residue i and i+1
                if bond_coverage is not None and i < n_aa - 1 and bond_coverage[i]:
                    # Observed cleavage after residue i - end this bag here (include residue i)
                    i += 1
                    break
                i += 1
            # Create bag from this segment
            bag_residues = sequence[bag_start:i]
            elements.append(Counter(bag_residues))

    return elements


def format_anchor_bag(sequence: str, bond_coverage: np.ndarray) -> str:
    """Format anchors and alphabetically sorted bags between observed cleavage sites.

    Parameters
    ----------
    sequence : str
        Unmodified peptide sequence.
    bond_coverage : np.ndarray
        Boolean array of length nAA - 1, indexed from the N terminus.

    Returns
    -------
    str
        Resolved residues and bracketed unresolved segments.
    """
    if not sequence:
        return ""
    if len(sequence) != len(bond_coverage) + 1:
        raise ValueError(f"Sequence length {len(sequence)} != mask length {len(bond_coverage) + 1}")
    return "".join(
        segment if len(segment) == 1 else _format_bag(segment)
        for segment in _iter_bond_segments(sequence, bond_coverage)
    )


def compute_anchor_bag(sequence: str, bond_coverage: np.ndarray) -> PartiallyResolvedSequence:
    """Build the anchor-bag representation of a peptide from its cleavage-site coverage.

    Parameters
    ----------
    sequence : str
        Peptide sequence.
    bond_coverage : np.ndarray
        Boolean array of shape (nAA-1,), True where the cleavage site was observed.

    Returns
    -------
    PartiallyResolvedSequence
        Resolved residues as anchors and unresolved stretches as bags.

    Examples
    --------
    >>> import numpy as np
    >>> from alphanovo.utils.anchor_bag import compute_anchor_bag
    >>> bonds = np.array([True, True, False, False, True, True])
    >>> compute_anchor_bag("PEPTIDE", bonds).to_string()
    'PE[IPT]DE'
    """
    resolved_mask = resolved_mask_from_bonds(bond_coverage)
    elements = build_anchor_bag(sequence, resolved_mask, bond_coverage)
    return PartiallyResolvedSequence(elements, sequence, bond_coverage, resolved_mask)
