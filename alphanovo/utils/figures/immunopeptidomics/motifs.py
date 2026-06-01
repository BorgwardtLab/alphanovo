"""HLA motif matrix construction and reference PSSM loading."""

import re
from pathlib import Path

import numpy as np

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# Proteome amino-acid background frequencies used by NetMHC PSSM scoring.
# Source: standard human-proteome composition; matches NetMHC's `log2(P/Q)` scoring.
PROTEOME_BG = {
    "A": 0.074,
    "R": 0.052,
    "N": 0.045,
    "D": 0.054,
    "C": 0.025,
    "Q": 0.034,
    "E": 0.054,
    "G": 0.074,
    "H": 0.026,
    "I": 0.068,
    "L": 0.099,
    "K": 0.058,
    "M": 0.025,
    "F": 0.047,
    "P": 0.039,
    "S": 0.057,
    "T": 0.051,
    "W": 0.013,
    "Y": 0.032,
    "V": 0.073,
}


def build_pfm(peptides: list[str]) -> np.ndarray:
    """Build a position-frequency matrix from equal-length peptides.

    Parameters
    ----------
    peptides : list[str]
        Equal-length peptide sequences.

    Returns
    -------
    np.ndarray
        Frequency matrix with shape ``(length, 20)``. Each row sums to 1.
    """
    length = len(peptides[0])
    counts = np.zeros((length, len(AMINO_ACIDS)))
    for pep in peptides:
        for pos, aa in enumerate(pep):
            if aa in AA_TO_IDX:
                counts[pos, AA_TO_IDX[aa]] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return counts / row_sums


def load_reference_pssm(mat_path: Path) -> np.ndarray:
    """Load a DTU MHCMotifViewer .mat file and convert to probabilities.

    The .mat files store NetMHC log-odds scores ``S(a, p) = log2(P(a|p) / Q(a))``
    where ``Q(a)`` is the proteome amino-acid background. We recover
    ``P(a|p) = Q(a) * 2^S(a, p)`` and renormalize each row to sum to 1 to absorb
    pseudocount/regularization residuals. I/L normalization is then applied
    (L merged into I) to match the pipeline's mass-spec convention.

    Parameters
    ----------
    mat_path : Path
        Path to the .mat file.

    Returns
    -------
    np.ndarray
        Probability matrix with shape ``(n_positions, 20)``.
    """
    header_cols: list[str] | None = None
    rows: list[list[float]] = []
    with open(mat_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "Last")):
                continue
            parts = stripped.split()
            if all(len(p) == 1 and p.isalpha() for p in parts):
                header_cols = parts
                continue
            scores = [float(x) for x in parts[2:]]
            rows.append(scores)

    if header_cols is None:
        header_cols = list(AMINO_ACIDS)

    pssm = np.array(rows)
    bg = np.array([PROTEOME_BG.get(aa, 0.05) for aa in header_cols])
    probs = bg[None, :] * np.power(2.0, pssm)
    probs = probs / probs.sum(axis=1, keepdims=True)

    col_idx = {aa: i for i, aa in enumerate(header_cols)}
    result = np.zeros((probs.shape[0], len(AMINO_ACIDS)))
    for i, aa in enumerate(AMINO_ACIDS):
        if aa in col_idx:
            result[:, i] = probs[:, col_idx[aa]]

    i_idx = AA_TO_IDX["I"]
    l_idx = AA_TO_IDX["L"]
    result[:, i_idx] += result[:, l_idx]
    result[:, l_idx] = 0.0

    return result


def find_reference_mat(allele: str, reference_dir: Path) -> Path | None:
    """Find the .mat file for an allele in the reference directory.

    Parameters
    ----------
    allele : str
        Allele name (e.g. ``HLA-A02:01``).
    reference_dir : Path
        Directory containing .mat files.

    Returns
    -------
    Path or None
        Path to the .mat file, or None if not found.
    """
    sanitized = allele.replace(":", "").replace("*", "")
    mat_path = reference_dir / f"{sanitized}.mat"
    if mat_path.exists():
        return mat_path
    sanitized_alt = re.sub(r"HLA-([A-C])(\d)", r"HLA-\g<1>0\2", sanitized)
    mat_path_alt = reference_dir / f"{sanitized_alt}.mat"
    return mat_path_alt if mat_path_alt.exists() else None


def probability_to_information_matrix(probabilities: np.ndarray) -> np.ndarray:
    """Convert amino-acid probabilities to information-content logo heights.

    Parameters
    ----------
    probabilities : np.ndarray
        Probability matrix with one position per row and amino acids in columns.

    Returns
    -------
    np.ndarray
        Information-content matrix with the same shape as ``probabilities``.
    """
    probs = np.asarray(probabilities, dtype=float)
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        raise ValueError("Probability rows must have nonzero mass")
    probs = probs / row_sums

    entropy_terms = np.zeros_like(probs)
    positive = probs > 0
    entropy_terms[positive] = probs[positive] * np.log2(probs[positive])
    entropy = -entropy_terms.sum(axis=1)
    information_content = np.log2(len(AMINO_ACIDS)) - entropy
    return probs * information_content[:, None]
