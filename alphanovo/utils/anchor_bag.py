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
from dataclasses import dataclass

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.utils.mass_equivalent import MassEquivalentVariant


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
        parts = []
        for e in self.elements:
            if isinstance(e, str):
                parts.append(e)
            else:
                parts.append(f"[{''.join(sorted(e.elements()))}]")
        return "".join(parts)

    def __repr__(self) -> str:
        return f"PartiallyResolvedSequence({self.to_string()}, resolution={self.resolution_ratio:.1%})"


@dataclass(frozen=True, slots=True)
class MassEquivalentCandidateCoverage:
    """Fragment coverage for one positional mass-equivalent candidate.

    Parameters
    ----------
    variant : MassEquivalentVariant
        Candidate sequence and the source interval it replaces.
    bond_coverage : numpy.ndarray or None
        Candidate-specific observed-cleavage mask. ``None`` means that the
        candidate could not be annotated and therefore remains unresolved.
    """

    variant: MassEquivalentVariant
    bond_coverage: np.ndarray | None


def bond_coverage_from_dense(
    fragment_matrix: np.ndarray,
    frag_start_idx: int,
    frag_stop_idx: int,
    intensity_threshold: float = 0.0,
) -> np.ndarray:
    """Extract cleavage site coverage from alphabase dense fragment intensity matrix.

    In the dense matrix:
    - Each row corresponds to a cleavage site (position between adjacent residues)
    - Columns are fragment types (b_z1, b_z2, y_z1, y_z2, etc.)
    - Non-zero intensity means that cleavage site was observed

    Args:
        fragment_matrix: Dense intensity matrix as numpy array (pre-converted from DataFrame)
        frag_start_idx: Start index in dense matrix for this precursor
        frag_stop_idx: Stop index in dense matrix for this precursor
        intensity_threshold: Minimum intensity to consider as "observed"

    Returns:
        Boolean array of shape (n_sites,) where n_sites = nAA - 1
    """
    frag_slice = fragment_matrix[frag_start_idx:frag_stop_idx]
    # A cleavage site is observed if ANY fragment type has intensity > threshold
    return np.asarray((frag_slice > intensity_threshold).any(axis=1))


def complementary_b_y_coverage_from_dense(
    fragment_matrix: np.ndarray,
    fragment_types: list[str],
    frag_start_idx: int,
    frag_stop_idx: int,
    intensity_threshold: float = 0.0,
) -> np.ndarray:
    """Extract cleavage coverage requiring complementary b- and y-ion evidence.

    Parameters
    ----------
    fragment_matrix : numpy.ndarray
        Dense fragment intensities with one column per charged fragment type.
    fragment_types : list of str
        Column names corresponding to ``fragment_matrix``.
    frag_start_idx, frag_stop_idx : int
        Half-open row range for one precursor.
    intensity_threshold : float, optional
        Minimum intensity considered observed.

    Returns
    -------
    numpy.ndarray
        Boolean cleavage mask. A site is covered only when at least one b-type
        and one y-type ion exceed the threshold.
    """
    if fragment_matrix.shape[1] != len(fragment_types):
        raise ValueError("fragment_types must match the dense fragment matrix columns")
    b_columns = [index for index, name in enumerate(fragment_types) if name == "b" or name.startswith("b_")]
    y_columns = [index for index, name in enumerate(fragment_types) if name == "y" or name.startswith("y_")]
    if not b_columns or not y_columns:
        raise ValueError("Complementary cleavage coverage requires both b- and y-type fragment columns")
    fragment_slice = fragment_matrix[frag_start_idx:frag_stop_idx]
    b_observed = (fragment_slice[:, b_columns] > intensity_threshold).any(axis=1)
    y_observed = (fragment_slice[:, y_columns] > intensity_threshold).any(axis=1)
    return np.asarray(b_observed & y_observed)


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


def _validate_mass_equivalent_candidate(
    sequence: str,
    candidate: MassEquivalentCandidateCoverage,
) -> None:
    variant = candidate.variant
    if not 0 <= variant.start < variant.stop <= len(sequence):
        raise ValueError(f"Candidate interval [{variant.start}, {variant.stop}) is outside {sequence!r}")
    if sequence[variant.start : variant.stop] != variant.original:
        raise ValueError(
            f"Candidate source {variant.original!r} does not match "
            f"{sequence[variant.start : variant.stop]!r} at [{variant.start}, {variant.stop})"
        )
    expected_sequence = sequence[: variant.start] + variant.replacement + sequence[variant.stop :]
    if variant.sequence != expected_sequence:
        raise ValueError(f"Candidate sequence {variant.sequence!r} does not match its positional substitution")
    if candidate.bond_coverage is None:
        return
    expected_bonds = max(len(variant.sequence) - 1, 0)
    if len(candidate.bond_coverage) != expected_bonds:
        raise ValueError(
            f"Candidate {variant.sequence!r} requires {expected_bonds} bonds, got {len(candidate.bond_coverage)}"
        )


def resolve_mass_equivalent_candidates(
    sequence: str,
    original_bond_coverage: np.ndarray,
    candidates: list[MassEquivalentCandidateCoverage],
) -> PartiallyResolvedSequence:
    """Resolve one peptide realization from candidate-specific fragment ladders.

    Every configured single-substitution realization competes as a complete
    peptide. Its evidence score is the number of cleavage sites supported by
    the existing anchor-bag ion rule. A unique highest-scoring realization is
    retained; tied realizations remain represented as bags over the source
    intervals where they differ. A candidate that could not be annotated also
    keeps its source interval unresolved rather than failing open.

    Parameters
    ----------
    sequence : str
        Original predicted peptide sequence.
    original_bond_coverage : numpy.ndarray
        Observed-cleavage mask for ``sequence``.
    candidates : list[MassEquivalentCandidateCoverage]
        Positional single-substitution candidates and their full-peptide
        cleavage masks.

    Returns
    -------
    PartiallyResolvedSequence
        Candidate-aware anchor-bag representation. Its ``original_sequence`` is
        the uniquely fragment-resolved realization, or ``sequence`` when the
        evidence does not select exactly one realization.
    """
    expected_bonds = max(len(sequence) - 1, 0)
    if len(original_bond_coverage) != expected_bonds:
        raise ValueError(
            f"Sequence length {len(sequence)} requires {expected_bonds} bonds, got {len(original_bond_coverage)}"
        )
    if not sequence:
        return PartiallyResolvedSequence(
            elements=[],
            original_sequence="",
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([], dtype=bool),
        )

    validated: dict[str, MassEquivalentCandidateCoverage] = {}
    unavailable: list[MassEquivalentCandidateCoverage] = []
    for candidate in candidates:
        _validate_mass_equivalent_candidate(sequence, candidate)
        if candidate.bond_coverage is None:
            unavailable.append(candidate)
            continue
        validated[candidate.variant.sequence] = candidate

    scored: list[tuple[int, MassEquivalentCandidateCoverage | None]] = [
        (int(np.count_nonzero(original_bond_coverage)), None)
    ]
    scored.extend(
        (int(np.count_nonzero(candidate.bond_coverage)), candidate)
        for candidate in validated.values()
        if candidate.bond_coverage is not None
    )
    best_score = max(score for score, _candidate in scored)
    winners = [candidate for score, candidate in scored if score == best_score]
    selected = winners[0] if len(winners) == 1 and not unavailable else None

    if selected is None:
        resolved_sequence = sequence
        bonds = original_bond_coverage.astype(bool, copy=True)
        ambiguous = [
            (candidate.variant.start, candidate.variant.stop) for candidate in winners if candidate is not None
        ]
        ambiguous.extend((candidate.variant.start, candidate.variant.stop) for candidate in unavailable)
    else:
        resolved_sequence = selected.variant.sequence
        assert selected.bond_coverage is not None
        bonds = selected.bond_coverage.astype(bool, copy=True)
        ambiguous = []

    forced_unresolved = np.zeros(len(resolved_sequence), dtype=bool)
    for start, stop in ambiguous:
        forced_unresolved[start:stop] = True
        bonds[start : stop - 1] = False

    resolved_mask = resolved_mask_from_bonds(bonds)
    resolved_mask[forced_unresolved] = False
    elements = build_anchor_bag(resolved_sequence, resolved_mask, bonds)
    return PartiallyResolvedSequence(
        elements=elements,
        original_sequence=resolved_sequence,
        bond_coverage=bonds,
        resolved_mask=resolved_mask,
    )


def compute_anchor_bag(
    sequence: str,
    fragment_matrix: np.ndarray,
    frag_start_idx: int,
    frag_stop_idx: int,
    intensity_threshold: float = 0.0,
) -> PartiallyResolvedSequence:
    """Compute anchor-bag representation using dense fragment matrix.

    Args:
        sequence: Peptide sequence
        fragment_matrix: Dense intensity matrix as numpy array (pre-converted from DataFrame)
        frag_start_idx: Start index in dense matrix
        frag_stop_idx: Stop index in dense matrix
        intensity_threshold: Minimum intensity to count as observed

    Returns:
        PartiallyResolvedSequence with resolved/unresolved segments
    """
    n_aa = len(sequence)

    if n_aa == 0:
        return PartiallyResolvedSequence(
            elements=[],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([], dtype=bool),
        )

    if n_aa == 1:
        return PartiallyResolvedSequence(
            elements=[sequence],
            original_sequence=sequence,
            bond_coverage=np.array([], dtype=bool),
            resolved_mask=np.array([True], dtype=bool),
        )

    bonds = bond_coverage_from_dense(fragment_matrix, frag_start_idx, frag_stop_idx, intensity_threshold)
    resolved_mask = resolved_mask_from_bonds(bonds)
    elements = build_anchor_bag(sequence, resolved_mask, bonds)

    return PartiallyResolvedSequence(
        elements=elements,
        original_sequence=sequence,
        bond_coverage=bonds,
        resolved_mask=resolved_mask,
    )


def compute_anchor_bag_for_library(
    speclib: SpecLibFlat,
    *,
    intensity_threshold: float = 0.0,
    require_complementary_b_y: bool = False,
) -> list[PartiallyResolvedSequence]:
    """Compute anchor bags for every precursor in a spectral library.

    Parameters
    ----------
    speclib : SpecLibFlat
        Spectral library with dense fragment annotations.
    intensity_threshold : float, optional
        Minimum fragment intensity considered observed.
    require_complementary_b_y : bool, optional
        Require both b- and y-type evidence at each covered cleavage.

    Returns
    -------
    list of PartiallyResolvedSequence
        One fragment-coverage representation per precursor.
    """
    if not hasattr(speclib, "_fragment_intensity_df") or speclib._fragment_intensity_df is None:
        raise ValueError("Dense matrices not available. Run add_dense_lib first.")

    precursor_df = speclib.precursor_df
    fragment_intensities = speclib._fragment_intensity_df
    fragment_matrix = fragment_intensities.to_numpy()
    fragment_types = list(fragment_intensities.columns)
    sequences = precursor_df["sequence"].tolist()
    frag_starts = precursor_df["frag_start_idx"].to_numpy(dtype=int)
    frag_stops = precursor_df["frag_stop_idx"].to_numpy(dtype=int)

    if not require_complementary_b_y:
        return [
            compute_anchor_bag(
                sequence=sequence.decode() if isinstance(sequence, bytes) else sequence,
                fragment_matrix=fragment_matrix,
                frag_start_idx=frag_starts[index],
                frag_stop_idx=frag_stops[index],
                intensity_threshold=intensity_threshold,
            )
            for index, sequence in enumerate(sequences)
        ]

    anchor_bags: list[PartiallyResolvedSequence] = []
    for index, value in enumerate(sequences):
        sequence = value.decode() if isinstance(value, bytes) else value
        if len(sequence) <= 1:
            anchor_bags.append(
                compute_anchor_bag(
                    sequence,
                    fragment_matrix,
                    frag_starts[index],
                    frag_stops[index],
                    intensity_threshold,
                )
            )
            continue
        bonds = complementary_b_y_coverage_from_dense(
            fragment_matrix,
            fragment_types,
            frag_starts[index],
            frag_stops[index],
            intensity_threshold,
        )
        resolved_mask = resolved_mask_from_bonds(bonds)
        anchor_bags.append(
            PartiallyResolvedSequence(
                elements=build_anchor_bag(sequence, resolved_mask, bonds),
                original_sequence=sequence,
                bond_coverage=bonds,
                resolved_mask=resolved_mask,
            )
        )
    return anchor_bags
