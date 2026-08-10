"""Screen repetitive de novo calls out of the search.

A de novo model that cannot resolve a spectrum fills it with the lightest residue it has.
Glycine at 57.02 Da is that residue, so long glycine runs are the failure mode.

Such a peptide cannot be scored. Reversed, a homopolymer is itself, so it matches the decoy
track as well as the target track and the competition must call it ambiguous. That is a
property of reversed-sequence decoys, not something a better score would fix.

It is also ruinously expensive. On the MPNST cohort 109 homopolymers resolve to 90% of every
provenance row, ``GGGGGGGGG`` alone to 5.3 million loci, and searching them halves throughput
for two accepted peptides in eleven thousand.

A commonest-residue share cannot see the *near*-homopolymer, because tryptic digestion is
guaranteed to put a K or an R on the end of one. Composition entropy can, so the screen tests
both and a peptide fails if either rule fires.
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

# A residue share of 1.0 cannot see the near-homopolymer that one cleavage residue breaks:
# `SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSK` scores 0.968 and passes, and strings like it are what the
# decoy track is made of. Composition entropy does see it, at 6.37 bits for thirty serines.
#
# Measured over the 46,583 target and 10,806 decoy PSMs of all 25 completed cohort runs: 8.0
# bits removes 1,144 decoy PSMs (10.6%) against 94 of 26,521 CDS target PSMs (0.35%), a 30-fold
# enrichment, and every one of the 388 unique target peptides it takes has a commonest-residue
# share of at least 0.625 -- `DDDDDDDDDDSS` and `KVKKKKKKKKKV` at 7.80 bits are typical. Nothing
# ordinary is lost, and only 1.7% of all rank-zero PSMs are screened.
#
# 9.0 bits was rejected: it doubles the CDS cost to 184 PSMs and begins taking real biology,
# starting with the collagen repeat `GPPGPPGPG` at 8.92 bits. Chasing the decoy track further is
# worse. Because `L * H` grows with length and 59% of decoys are 8-mers against 7% of CDS
# targets, a high cut is a length filter in disguise: 30.0 bits removes 99.9% of decoys but also
# 15,093 CDS target PSMs (56.9%), and 14.5 bits removes 18.4% of target PSMs -- the same scale as
# the 0.70 residue-share regression above, which is the one outcome this must not reproduce.
COMPOSITION_ENTROPY_MIN = 8.0


def _commonest_share(counts: Counter, length: int) -> float:
    """Return the commonest residue's share of a peptide of ``length``."""
    return max(counts.values()) / length


def _entropy_bits(counts: Counter, length: int) -> float:
    """Return ``L * H`` in bits for a peptide of ``length`` with residue ``counts``."""
    # Summing ``c * log2(L / c)`` is ``L * H`` without a negation, so a homopolymer lands on
    # positive zero rather than the -0.0 that would leak into every downstream comparison.
    return sum(count * np.log2(length / count) for count in counts.values())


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
        fractions[index] = _commonest_share(Counter(sequence), len(sequence))
    assert ((fractions > 0) & (fractions <= 1)).all(), "a residue share is a fraction of the peptide"
    return fractions


def composition_entropy(sequences: np.ndarray) -> np.ndarray:
    """Return each peptide's Shannon composition entropy in bits.

    For a peptide of length ``L`` whose residue counts are ``c_i``, this is ``L * H`` with
    ``H = -sum(p_i * log2(p_i))`` and ``p_i = c_i / L``. Scaling by ``L`` keeps the measure on
    the scale of the peptide, so a long diverse peptide is far from a long repetitive one even
    though both spread their residues over the same alphabet.

    Parameters
    ----------
    sequences : numpy.ndarray
        Peptide sequences.

    Returns
    -------
    numpy.ndarray
        Entropy in bits; 0.0 for a homopolymer, ``L * log2(L)`` when every residue differs.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.complexity import composition_entropy
    >>> [round(float(value), 2) for value in composition_entropy(np.array(["GGGG", "PEPTIDEK"]))]
    [0.0, 20.0]
    >>> round(float(composition_entropy(np.array(["SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSK"]))[0]), 2)
    6.37
    """
    assert sequences.ndim == 1, "sequences must be a one-dimensional array"
    entropies = np.zeros(len(sequences), dtype=float)
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        assert length >= 1, "an empty peptide has no complexity"
        entropies[index] = _entropy_bits(Counter(sequence), length)
    assert (entropies >= 0).all(), "an entropy is a non-negative number of bits"
    return entropies


def is_low_complexity(
    sequences: np.ndarray,
    max_top_residue_fraction: float = TOP_RESIDUE_FRACTION_MAX,
    min_composition_entropy: float = COMPOSITION_ENTROPY_MIN,
) -> np.ndarray:
    """Return which peptides are too repetitive to search usefully.

    A peptide fails if either rule fires. The two catch different things: the residue share
    catches a peptide dominated by one residue at any length, while the entropy catches a
    peptide whose composition is impoverished however its commonest residue is diluted.

    At the shipped constants the share rule is contained in the entropy rule, since a pure
    homopolymer carries zero bits: it screens nothing the entropy floor would not, and stays as
    an independently tunable floor of its own.

    Parameters
    ----------
    sequences : numpy.ndarray
        Peptide sequences.
    max_top_residue_fraction : float, optional
        Inclusive threshold on the commonest residue's share.
    min_composition_entropy : float, optional
        Exclusive floor on composition entropy in bits.

    Returns
    -------
    numpy.ndarray
        Boolean mask, true where the peptide is low complexity.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.complexity import is_low_complexity
    >>> peptides = np.array(["GGGGGGGGG", "SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSK", "PEPTIDEK"])
    >>> list(is_low_complexity(peptides))
    [np.True_, np.True_, np.False_]
    """
    assert 0.0 < max_top_residue_fraction <= 1.0, "a residue-share threshold is a fraction"
    assert min_composition_entropy >= 0.0, "an entropy threshold is a non-negative number of bits"
    assert sequences.ndim == 1, "sequences must be a one-dimensional array"
    shares = np.zeros(len(sequences), dtype=float)
    entropies = np.zeros(len(sequences), dtype=float)
    # Both rules read the same residue counts, so the screen counts each peptide once. It runs
    # over every rank-zero PSM of a run, ahead of the search.
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        assert length >= 1, "an empty peptide has no complexity"
        counts = Counter(sequence)
        shares[index] = _commonest_share(counts, length)
        entropies[index] = _entropy_bits(counts, length)
    repetitive = shares >= max_top_residue_fraction
    impoverished = entropies < min_composition_entropy
    return repetitive | impoverished
