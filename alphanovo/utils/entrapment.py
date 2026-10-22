"""Reported-PSM acceptance shared by DDA entrapment and Figure 5."""

import math

ACCEPT_PROBABILITY = 0.99


REPORTED_PSM_ACCEPTANCE = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "unit": "accepted target PSM before peptide deduplication",
    "apply_to": "all search arms and target assignment classes",
}


def passes_percolator_probability(probability: str | float) -> bool:
    """Require the reported accepted-PSM probability used by DDA entrapment.

    Parameters
    ----------
    probability : str or float
        ``Probability`` from the independently filtered Philosopher PSM report.

    Returns
    -------
    bool
        Whether the reported probability meets the inclusive acceptance threshold.

    Raises
    ------
    ValueError
        If the reported probability is missing, nonfinite or outside its domain.
    """
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid reported Percolator probability: {probability!r}")
    return value >= ACCEPT_PROBABILITY
