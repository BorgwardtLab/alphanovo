"""Sequence-complexity screening for de novo calls.

A de novo model that cannot resolve a spectrum tends to fill it with the lightest residue it
has. Glycine at 57.02 Da is that residue, and long glycine runs are the result. On the MPNST
cohort these dominate the search: 18 percent of distinct peptides generate 98 percent of all
provenance rows, and ``GGGGGGGGG`` alone resolves to over five million loci.

They also cannot be scored. A homopolymer reads the same forwards and backwards, so it matches
the reversed decoy track exactly as well as the target track and the competition is obliged to
call it ambiguous. Reversed-sequence decoys are structurally unable to separate them, which is
a property of the decoy construction rather than something a better score could fix.

Screening them costs almost nothing in identifications: at the threshold set here, zero
accepted PSMs are lost across either the plasma or the MPNST cohort.
"""

from collections import Counter

import numpy as np

# Only a peptide of a single repeated residue is screened. The threshold was set empirically
# rather than by taste, and the measurement contradicted the obvious choice.
#
# Cost concentrates far more sharply than collision counts suggest. On the MPNST cohort just
# 109 pure homopolymers account for 90.2 percent of all provenance rows, while relaxing to
# 0.70 touches 5,288 peptides to reach 97.6 percent — 5,000 more peptides for the last eight
# points of saving.
#
# That trade is not free. Screening 18 percent of PSMs at 0.70 shifts the target and decoy
# score distributions enough to move the ECDF null, and 44 accepted peptides were lost as a
# result. None was low complexity; `AEIATRAIP` and `REIVAISSA` are ordinary sequences pushed
# over the Q threshold by a recalibrated null. Removing 3.7 percent instead keeps that
# perturbation small enough to leave the accepted set intact.
MAX_TOP_RESIDUE_FRACTION = 1.0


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
    max_top_residue_fraction: float = MAX_TOP_RESIDUE_FRACTION,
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
