"""Genetic-code translation and stop-delimited ORF extraction."""

from collections.abc import Iterator

import numpy as np

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: dict[str, str] = {
    a + b + c: _AAS[i] for i, (a, b, c) in enumerate((x, y, z) for x in _BASES for y in _BASES for z in _BASES)
}
_BASE_CODES = np.full(256, 4, dtype=np.uint8)
_BASE_CODES[np.frombuffer(_BASES.encode("ascii"), dtype=np.uint8)] = np.arange(4, dtype=np.uint8)
_TRANSLATION_TABLE = np.full(125, ord("X"), dtype=np.uint8)
for _index, _aa in enumerate(_AAS):
    _first, _second, _third = _index // 16, (_index // 4) % 4, _index % 4
    _TRANSLATION_TABLE[_first * 25 + _second * 5 + _third] = ord(_aa)
_VECTORIZED_MIN_BASES = 150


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
    usable_bases = (len(seq) - frame) // 3 * 3
    if usable_bases <= 0:
        return ""
    if usable_bases < _VECTORIZED_MIN_BASES:
        end = frame + usable_bases
        return "".join(CODON_TABLE.get(seq[index : index + 3], "X") for index in range(frame, end, 3))
    encoded = np.frombuffer(
        seq.encode("ascii", errors="replace"),
        dtype=np.uint8,
        count=usable_bases,
        offset=frame,
    ).reshape(-1, 3)
    base_codes = _BASE_CODES[encoded]
    codon_indices = base_codes[:, 0] * 25 + base_codes[:, 1] * 5 + base_codes[:, 2]
    return _TRANSLATION_TABLE[codon_indices].tobytes().decode("ascii")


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
