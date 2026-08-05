"""Screen repetitive de novo calls out of the search.

A de novo model that cannot resolve a spectrum fills it with the lightest residue it has.
Glycine at 57.02 Da is that residue, so long glycine runs are the failure mode.

Such a peptide cannot be scored. Reversed, a homopolymer is itself, so it matches the decoy
track as well as the target track and the competition must call it ambiguous. That is a
property of reversed-sequence decoys, not something a better score would fix.

It is also ruinously expensive. On the MPNST cohort 109 homopolymers resolve to 90% of every
provenance row, ``GGGGGGGGG`` alone to 5.3 million loci, and searching them halves throughput
for two accepted peptides in eleven thousand.
"""

from collections import Counter

import numpy as np

# Screen a peptide only when a single residue repeats end to end.
#
# Relaxing this to 0.70 removes a further 7% of provenance rows but also removes 18% of all
# PSMs, and that shifts the target and decoy score distributions enough to move the ECDF null.
# Forty-four accepted peptides were lost that way, none of them repetitive: `AEIATRAIP` and
# `REIVAISSA` are ordinary sequences pushed over the Q threshold by a recalibrated null.
# Screening 3.7% instead leaves the accepted set untouched.
TOP_RESIDUE_FRACTION_MAX = 1.0


def top_residue_fractions(sequences: np.ndarray) -> np.ndarray:
    """Return each peptide's commonest-residue share of its own length.

    Parameters
    ----------
    sequences : numpy.ndarray
        Peptide sequences.

    Returns
    -------
    numpy.ndarray
        Fraction in ``(0, 1]``; 1.0 for a homopolymer.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.complexity import top_residue_fractions
    >>> [round(float(value), 2) for value in top_residue_fractions(np.array(["GGGG", "PEPTIDEK"]))]
    [1.0, 0.25]
    """
    assert sequences.ndim == 1, "sequences must be a one-dimensional array"
    fractions = np.zeros(len(sequences), dtype=float)
    for index, sequence in enumerate(sequences):
        assert len(sequence) >= 1, "an empty peptide has no complexity"
        fractions[index] = Counter(sequence).most_common(1)[0][1] / len(sequence)
    assert ((fractions > 0) & (fractions <= 1)).all(), "a residue share is a fraction of the peptide"
    return fractions


def is_low_complexity(
    sequences: np.ndarray,
    max_top_residue_fraction: float = TOP_RESIDUE_FRACTION_MAX,
) -> np.ndarray:
    """Return which peptides are too repetitive to search usefully.

    Parameters
    ----------
    sequences : numpy.ndarray
        Peptide sequences.
    max_top_residue_fraction : float, optional
        Inclusive threshold on the commonest residue's share.

    Returns
    -------
    numpy.ndarray
        Boolean mask, true where the peptide is low complexity.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.complexity import is_low_complexity
    >>> list(is_low_complexity(np.array(["GGGGGGGGG", "PEPTIDEK"])))
    [np.True_, np.False_]
    """
    assert 0.0 < max_top_residue_fraction <= 1.0, "a residue-share threshold is a fraction"
    if len(sequences) == 0:
        return np.zeros(0, dtype=bool)
    return top_residue_fractions(sequences) >= max_top_residue_fraction
