"""Genetic-code translation and stop-delimited ORF extraction."""

from collections.abc import Iterator

import numpy as np

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: dict[str, str] = {
    a + b + c: _AAS[i] for i, (a, b, c) in enumerate((x, y, z) for x in _BASES for y in _BASES for z in _BASES)
}
MITOCHONDRIAL_CODON_TABLE = {
    **CODON_TABLE,
    "ATA": "M",
    "TGA": "W",
    "AGA": "*",
    "AGG": "*",
}
_BASE_CODES = np.full(256, 4, dtype=np.uint8)
_BASE_CODES[np.frombuffer(_BASES.encode("ascii"), dtype=np.uint8)] = np.arange(4, dtype=np.uint8)
_TRANSLATION_TABLE = np.full(125, ord("X"), dtype=np.uint8)
for _index, _aa in enumerate(_AAS):
    _first, _second, _third = _index // 16, (_index // 4) % 4, _index % 4
    _TRANSLATION_TABLE[_first * 25 + _second * 5 + _third] = ord(_aa)
_VECTORIZED_BASES_MIN = 150


def is_mitochondrial_contig(chrom: str) -> bool:
    """Return whether a human reference contig uses the vertebrate mitochondrial code."""
    normalized = chrom.strip().upper()
    normalized = normalized.removeprefix("CHR")
    return normalized in {"M", "MT"}


def translate_frame(seq: str, frame: int, *, mitochondrial: bool = False) -> str:
    """Translate one frame; ambiguous codons become ``"X"`` and trailing bases are dropped.

    Parameters
    ----------
    seq : str
        Nucleotide sequence. Must be uppercase: ``_BASE_CODES`` and ``CODON_TABLE`` map only
        ``ACGT``, so a soft-masked FASTA would translate to all-``X`` and yield zero ORFs with no
        error. The reference is uppercased once at load (``cli.py``, ``parse_fasta`` result), which
        is cheaper than rechecking a 375 kb window on every one of the six frame calls per window.
    frame : int
        Reading-frame offset (0, 1, or 2).
    mitochondrial : bool, optional
        Use the vertebrate mitochondrial genetic code. The default is ``False``.

    Returns
    -------
    str
        Amino-acid sequence with ``"*"`` for stops and ``"X"`` for unknown codons.
    """
    # frame 3 would silently return a frame-0 translation shifted by one codon, and a negative
    # frame corrupts the scalar path but raises inside np.frombuffer on the vectorized one, so
    # the same bad input fails differently either side of _VECTORIZED_BASES_MIN. Every call site
    # passes a literal 0, 1 or 2.
    assert frame in (0, 1, 2), "a reading frame is one of three codon offsets"
    usable_bases = (len(seq) - frame) // 3 * 3
    if usable_bases <= 0:
        return ""
    if mitochondrial:
        end = frame + usable_bases
        return "".join(MITOCHONDRIAL_CODON_TABLE.get(seq[index : index + 3], "X") for index in range(frame, end, 3))
    if usable_bases < _VECTORIZED_BASES_MIN:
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
    """Yield ``(aa_offset, orf)`` for maximal unambiguous runs.

    Stop codons and unknown codons both terminate an ORF, so peptide queries
    cannot match through ambiguous reference bases.

    Parameters
    ----------
    aa : str
        Amino-acid sequence containing ``"*"`` stops or ``"X"`` unknowns.
    min_len : int
        Minimum length of a reported ORF.

    Yields
    ------
    tuple[int, str]
        The amino-acid offset of each unambiguous run and the run itself.
    """
    offset = 0
    for chunk in aa.replace("X", "*").split("*"):
        if len(chunk) >= min_len:
            yield offset, chunk
        offset += len(chunk) + 1
