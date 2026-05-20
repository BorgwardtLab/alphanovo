"""Shared utilities for motif comparison across the logo pipeline.

Provides position-frequency matrix construction, reference PSSM loading,
allele file lookup, and IC-weighted motif comparison metrics.
"""

import re
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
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


def compare_pfms(observed: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Compare two position-frequency matrices.

    Parameters
    ----------
    observed : np.ndarray
        Observed PFM from pipeline binders, shape ``(n_positions, 20)``.
    reference : np.ndarray
        Reference PFM, shape ``(n_positions, 20)``.

    Returns
    -------
    dict[str, float]
        Per-position Pearson correlations and Jensen-Shannon divergences,
        plus overall means and IC-weighted means.
    """
    metrics: dict[str, float] = {}
    spearman_values = []
    js_values = []
    ic_weights = []

    n_positions = min(len(observed), len(reference))

    for pos in range(n_positions):
        obs_row = np.clip(observed[pos], 1e-10, None)
        ref_row = np.clip(reference[pos], 1e-10, None)
        obs_row = obs_row / obs_row.sum()
        ref_row = ref_row / ref_row.sum()

        r, _ = spearmanr(obs_row, ref_row)
        js = jensenshannon(obs_row, ref_row)
        ic = float(np.log2(len(AMINO_ACIDS)) + np.sum(ref_row * np.log2(ref_row)))

        metrics[f"spearman_p{pos}"] = r
        metrics[f"js_p{pos}"] = js
        metrics[f"ic_p{pos}"] = ic
        spearman_values.append(r)
        js_values.append(js)
        ic_weights.append(ic)

    ic_arr = np.array(ic_weights)
    spearman_arr = np.array(spearman_values)
    js_arr = np.array(js_values)

    metrics["spearman_mean"] = float(np.mean(spearman_arr))
    metrics["js_mean"] = float(np.mean(js_arr))

    if ic_arr.sum() > 0:
        w = ic_arr / ic_arr.sum()
        metrics["spearman_ic_weighted"] = float(np.sum(w * spearman_arr))
        metrics["js_ic_weighted"] = float(np.sum(w * js_arr))
    else:
        metrics["spearman_ic_weighted"] = metrics["spearman_mean"]
        metrics["js_ic_weighted"] = metrics["js_mean"]

    return metrics


def compute_ic_weighted_means(observed: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Compute IC-weighted Spearman correlation and JSD between two PFMs.

    Lightweight version of :func:`compare_pfms` that returns only the
    aggregate IC-weighted metrics, without per-position detail. Used in
    the bootstrap inner loop where per-position output is not needed.

    Parameters
    ----------
    observed : np.ndarray
        Observed PFM, shape ``(n_positions, 20)``.
    reference : np.ndarray
        Reference PFM, shape ``(n_positions, 20)``.

    Returns
    -------
    tuple[float, float]
        ``(spearman_ic_weighted, jsd_ic_weighted)``.
    """
    n_positions = min(len(observed), len(reference))
    spearman_vals = np.empty(n_positions)
    js_vals = np.empty(n_positions)
    ic_weights = np.empty(n_positions)

    for pos in range(n_positions):
        obs_row = np.clip(observed[pos], 1e-10, None)
        ref_row = np.clip(reference[pos], 1e-10, None)
        obs_row = obs_row / obs_row.sum()
        ref_row = ref_row / ref_row.sum()
        r, _ = spearmanr(obs_row, ref_row)
        spearman_vals[pos] = r
        js_vals[pos] = jensenshannon(obs_row, ref_row)
        ic_weights[pos] = float(np.log2(len(AMINO_ACIDS)) + np.sum(ref_row * np.log2(ref_row)))

    if ic_weights.sum() > 0:
        w = ic_weights / ic_weights.sum()
        return float(np.sum(w * spearman_vals)), float(np.sum(w * js_vals))
    return float(np.mean(spearman_vals)), float(np.mean(js_vals))
