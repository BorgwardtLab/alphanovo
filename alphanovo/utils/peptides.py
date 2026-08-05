"""Shared peptide-sequence normalization helpers."""

from typing import Literal


def normalize_peptide_sequence(sequence: str, *, il_canonical: Literal["I", "L"] = "L") -> str:
    """Normalize a peptide sequence for identity comparisons.

    Parameters
    ----------
    sequence : str
        Peptide sequence to normalize.
    il_canonical : {"I", "L"}
        Residue used to represent the mass-indistinguishable I/L pair.

    Returns
    -------
    str
        Trimmed, upper-case sequence with I/L collapsed.
    """
    normalized = sequence.strip().upper()
    if il_canonical == "L":
        return normalized.replace("I", "L")
    return normalized.replace("L", "I")
