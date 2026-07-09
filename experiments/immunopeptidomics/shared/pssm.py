"""Reference-motif PSSM construction, reproducing the MHC Motif Viewer method.

The MHC Motif Viewer builds each class-I motif by scoring one million random natural
9-mers with NetMHCpan, keeping the top 1% predicted binders, and computing a
position-specific scoring matrix with *sequence weighting* and *low-count correction*
(Rapin et al., MHC Motif Viewer; https://pmc.ncbi.nlm.nih.gov/articles/PMC2613509/).

This module implements that PSSM step:

- Henikoff & Henikoff position-based sequence weights to down-weight redundant binders.
- BLOSUM62 pseudocounts for low-count correction.
- Log-odds ``S(a, p) = log2(P(a, p) / Q(a))`` against the proteome background ``Q``,
  written in the DTU ``.mat`` format that :func:`shared.motifs.load_reference_pssm`
  already parses.
"""

import tempfile
from pathlib import Path

import numpy as np

from experiments.immunopeptidomics.shared.motifs import (
    AA_TO_IDX,
    AMINO_ACIDS,
    PROTEOME_BG,
    load_reference_pssm,
)

# Canonical BLOSUM62 in NCBI column order; reindexed to AMINO_ACIDS below.
_BLOSUM62_ORDER = tuple("ARNDCQEGHILKMFPSTWYV")
_BLOSUM62_ROWS = (
    (4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0),
    (-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3),
    (-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3),
    (-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3),
    (0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),
    (-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2),
    (-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2),
    (0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3),
    (-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3),
    (-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3),
    (-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1),
    (-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2),
    (-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1),
    (-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1),
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2),
    (1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2),
    (0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0),
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3),
    (-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1),
    (0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4),
)

DEFAULT_BETA = 200.0  # Nielsen/NNAlign pseudocount weight.


def _blosum62_conditionals() -> np.ndarray:
    """BLOSUM62 conditional probabilities ``q(a | b)`` in AMINO_ACIDS order.

    Reconstructs target frequencies ``q(a, b) = p(a) p(b) 2**(s(a,b)/2)`` from the
    half-bit BLOSUM62 scores and the proteome background ``p``, then normalizes each
    column so ``sum_a q(a | b) = 1``.

    Returns
    -------
    np.ndarray
        ``(20, 20)`` array; column ``b`` is the pseudocount distribution over ``a``
        contributed by an observed residue ``b``.
    """
    bg = np.array([PROTEOME_BG[aa] for aa in AMINO_ACIDS])
    scores = np.zeros((len(AMINO_ACIDS), len(AMINO_ACIDS)))
    for i, a in enumerate(_BLOSUM62_ORDER):
        for j, b in enumerate(_BLOSUM62_ORDER):
            scores[AA_TO_IDX[a], AA_TO_IDX[b]] = _BLOSUM62_ROWS[i][j]
    joint = bg[:, None] * bg[None, :] * np.power(2.0, scores / 2.0)
    return joint / joint.sum(axis=0, keepdims=True)


_BLOSUM62_COND = _blosum62_conditionals()


def henikoff_weights(index_array: np.ndarray) -> np.ndarray:
    """Henikoff & Henikoff position-based sequence weights.

    Each sequence's weight is the mean over positions of ``1 / (r_p * n_{s,p})`` where
    ``r_p`` is the number of distinct residues at position ``p`` and ``n_{s,p}`` is the
    count of sequence ``s``'s residue at that position. Weights are scaled so they sum
    to the number of sequences.

    Parameters
    ----------
    index_array : np.ndarray
        ``(n_seq, length)`` integer array of amino-acid indices (0-19).

    Returns
    -------
    np.ndarray
        ``(n_seq,)`` sequence weights summing to ``n_seq``.
    """
    n_seq, length = index_array.shape
    weights = np.zeros(n_seq)
    for pos in range(length):
        col = index_array[:, pos]
        counts = np.bincount(col, minlength=len(AMINO_ACIDS))
        distinct = np.count_nonzero(counts)
        weights += 1.0 / (distinct * counts[col])
    weights /= length
    return weights * n_seq / weights.sum()


def build_logodds_pssm(peptides: list[str], beta: float = DEFAULT_BETA) -> np.ndarray:
    """Build a log-odds PSSM from binder peptides, Motif-Viewer style.

    Parameters
    ----------
    peptides : list[str]
        Equal-length binder peptides (typically the top 1% NetMHCpan binders).
    beta : float
        Pseudocount weight. Observed weighted counts get weight ``alpha = Neff - 1``.

    Returns
    -------
    np.ndarray
        ``(length, 20)`` log-odds matrix ``S(a, p) = log2(P(a, p) / Q(a))`` in
        AMINO_ACIDS column order.

    Example
    -------
    >>> peps = ["SLLPAIVEL"] * 50 + [" ILDTAGKEV"[1:]] * 50
    >>> pssm = build_logodds_pssm(peps)
    >>> pssm.shape
    (9, 20)
    """
    length = len(peptides[0])
    if any(len(p) != length for p in peptides):
        raise ValueError("peptides must be equal length")
    index_array = np.array([[AA_TO_IDX[aa] for aa in pep] for pep in peptides])

    weights = henikoff_weights(index_array)
    neff = weights.sum()  # equals n_seq by construction
    alpha = max(neff - 1.0, 0.0)

    bg = np.array([PROTEOME_BG[aa] for aa in AMINO_ACIDS])
    pssm = np.zeros((length, len(AMINO_ACIDS)))
    for pos in range(length):
        counts = np.zeros(len(AMINO_ACIDS))
        np.add.at(counts, index_array[:, pos], weights)
        f = counts / counts.sum()
        g = _BLOSUM62_COND @ f  # pseudocount distribution
        p = (alpha * f + beta * g) / (alpha + beta)
        pssm[pos] = np.log2(p / bg)
    return pssm


def write_dtu_mat(pssm: np.ndarray, allele: str, path: Path) -> None:
    """Write a log-odds PSSM in the DTU MHCMotifViewer ``.mat`` format.

    Parameters
    ----------
    pssm : np.ndarray
        ``(length, 20)`` log-odds matrix in AMINO_ACIDS column order.
    allele : str
        Allele label for the header, e.g. ``HLA-A0201``.
    path : Path
        Output ``.mat`` path.
    """
    header_order = tuple("ARNDCQEGHILKMFPSTWYV")
    reindex = [AA_TO_IDX[aa] for aa in header_order]
    lines = [f"#{allele}", "", "Last position-specific scoring matrix computed"]
    lines.append("    " + " ".join(f"{aa:>7}" for aa in header_order))
    for pos in range(pssm.shape[0]):
        row = pssm[pos, reindex]
        cells = " ".join(f"{v:7.3f}" for v in row)
        lines.append(f"{pos + 1:>3} A {cells}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _self_check() -> None:
    """Assert the PSSM recovers a planted anchor and matches DTU round-trip."""
    rng = np.random.default_rng(0)
    aas = list(AMINO_ACIDS)
    # 2000 peptides with a hard F anchor at position 2 and V anchor at position 9.
    # F/V avoid the loader's I/L merge so the round-trip check is unambiguous.
    peps = []
    for _ in range(2000):
        seq = [aas[rng.integers(20)] for _ in range(9)]
        seq[1] = "F"
        seq[8] = "V"
        peps.append("".join(seq))
    pssm = build_logodds_pssm(peps)
    assert pssm.shape == (9, 20)
    # Anchor residues must dominate their columns.
    assert aas[int(pssm[1].argmax())] == "F", "position-2 anchor not recovered"
    assert aas[int(pssm[8].argmax())] == "V", "position-9 anchor not recovered"
    # Non-anchor positions are near-flat: max log-odds much smaller than anchors.
    assert pssm[0].max() < pssm[1].max(), "flat position should be weaker than anchor"

    # DTU round-trip: write then reload as probabilities, check anchor is dominant.
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "HLA-TEST.mat"
        write_dtu_mat(pssm, "HLA-TEST", out)
        probs = load_reference_pssm(out)
    assert probs.shape == (9, 20)
    assert aas[int(probs[1].argmax())] == "F", "round-trip lost position-2 anchor"
    print("pssm self-check OK")


if __name__ == "__main__":
    _self_check()
