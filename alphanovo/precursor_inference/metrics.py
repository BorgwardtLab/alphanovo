"""Evaluation helpers for precursor inference."""

from collections.abc import Iterable, Sequence

import numpy as np
from alphabase.constants.atom import MASS_PROTON


def compute_expected_sum(precursor_mz: float, charge: int) -> float:
    """Compute expected y+b complementary sum from precursor m/z and charge.

    Parameters
    ----------
    precursor_mz : float
        Precursor m/z.
    charge : int
        Precursor charge.

    Returns
    -------
    float
        Expected sum for singly charged complementary ions.

    Example
    -------
    >>> from alphanovo.precursor_inference.metrics import compute_expected_sum
    >>> round(compute_expected_sum(500.0, 2), 6)
    1000.0
    """
    neutral_mass = precursor_mz * charge - charge * MASS_PROTON
    return neutral_mass + 2 * MASS_PROTON


def ppm_error(observed: float, expected: float) -> float:
    """Compute PPM error between observed and expected values."""
    if expected == 0:
        return float("inf")
    return abs(observed - expected) / expected * 1e6


def within_ppm(observed: float, expected: float, ppm_tolerance: float) -> bool:
    """Check if observed is within ppm tolerance of expected."""
    tolerance = expected * ppm_tolerance / 1e6
    return abs(observed - expected) <= tolerance


def rank_of_expected(
    candidates: Sequence[float],
    expected_sum: float,
    ppm_tolerance: float = 20.0,
) -> int:
    """Return 1-based rank of expected sum in candidates (0 if not found).

    Parameters
    ----------
    candidates : Sequence[float]
        Ordered candidate sums.
    expected_sum : float
        Expected complementary sum.
    ppm_tolerance : float
        PPM tolerance for a match.

    Returns
    -------
    int
        Rank (1-based) if found, otherwise 0.

    Example
    -------
    >>> from alphanovo.precursor_inference.metrics import rank_of_expected
    >>> rank_of_expected([100.0, 200.0, 300.0], expected_sum=200.0, ppm_tolerance=20.0)
    2
    """
    for rank, candidate in enumerate(candidates, start=1):
        if within_ppm(candidate, expected_sum, ppm_tolerance):
            return rank
    return 0


def topk_hits(
    candidates: Sequence[float],
    expected_sum: float,
    ks: Iterable[int] = (1, 3, 5, 10),
    ppm_tolerance: float = 20.0,
) -> dict[int, bool]:
    """Compute top-k correctness for multiple k values."""
    rank = rank_of_expected(candidates, expected_sum, ppm_tolerance=ppm_tolerance)
    return {int(k): bool(rank and rank <= k) for k in ks}


def window_consistency(
    neutral_mass: float,
    precursor_mz: float,
    charge_hypotheses: Iterable[int],
    window_half_width: float,
) -> bool:
    """Check if a neutral mass could fall inside an isolation window.

    Parameters
    ----------
    neutral_mass : float
        Neutral mass estimate (M).
    precursor_mz : float
        Isolation window center (precursor m/z).
    charge_hypotheses : Iterable[int]
        Charge hypotheses to test.
    window_half_width : float
        Half width of the isolation window in Th.

    Returns
    -------
    bool
        True if any hypothesis maps into the isolation window.
    """
    for charge in charge_hypotheses:
        if charge < 1:
            continue
        candidate_mz = (neutral_mass + charge * MASS_PROTON) / charge
        if abs(candidate_mz - precursor_mz) <= window_half_width:
            return True
    return False


def to_candidate_sums(candidates: Iterable[float | np.floating]) -> list[float]:
    """Normalize candidate mass values to a Python list of floats."""
    return [float(value) for value in candidates]
