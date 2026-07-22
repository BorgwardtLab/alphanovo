"""Genetic-code translation and stop-delimited ORF extraction."""

from __future__ import annotations

from collections.abc import Iterator

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: dict[str, str] = {
    a + b + c: _AAS[i] for i, (a, b, c) in enumerate((x, y, z) for x in _BASES for y in _BASES for z in _BASES)
}


def translate_frame(seq: str, frame: int) -> str:
    """Translate ``seq[frame:]`` codon by codon; non-ACGT codon -> ``"X"``, trailing 1-2 nt dropped.

    Parameters
    ----------
    seq : str
        Nucleotide sequence.
    frame : int
        Reading-frame offset (0, 1, or 2).

    Returns
    -------
    str
        Amino-acid sequence with ``"*"`` for stops and ``"X"`` for unknown codons.
    """
    s = seq[frame:]
    n = len(s) - (len(s) % 3)
    return "".join(CODON_TABLE.get(s[i : i + 3], "X") for i in range(0, n, 3))


def iter_orfs(aa: str, min_len: int) -> Iterator[tuple[int, str]]:
    """Yield ``(aa_offset, orf)`` for maximal stop-free runs of length >= ``min_len``.

    Parameters
    ----------
    aa : str
        Amino-acid sequence (may contain ``"*"`` stop characters).
    min_len : int
        Minimum length of a reported ORF.

    Yields
    ------
    tuple[int, str]
        The amino-acid offset of each stop-free run and the run itself.
    """
    offset = 0
    for chunk in aa.split("*"):
        if len(chunk) >= min_len:
            yield offset, chunk
        offset += len(chunk) + 1
