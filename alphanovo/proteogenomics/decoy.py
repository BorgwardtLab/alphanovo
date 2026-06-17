"""Reversed-sequence decoy database generation (PRISM-style null)."""

from __future__ import annotations


def reverse_sequence(seq: str) -> str:
    """Return ``seq`` reversed (not reverse-complemented); preserves base composition.

    Parameters
    ----------
    seq : str
        Nucleotide sequence.

    Returns
    -------
    str
        The reversed sequence.
    """
    return seq[::-1]
