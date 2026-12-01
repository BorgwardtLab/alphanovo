"""Paired HLA motif populations, I/L normalization, and mirror-logo similarity."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from experiments.benchmark.evaluation import ENTRY_KEYS

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


@dataclass
class MirrorPopulation:
    """Eligible search sequences, same-entry search/prediction pairs and filtering counts.

    Motif agreement measures binding plausibility conditional on the binding predictor.
    """

    search: list[str]
    paired_search: list[str]
    paired_prediction: list[str]
    counts: dict[str, int]


def sample_alleles(gt: pd.DataFrame) -> dict[str, list[str]]:
    """Read each sample's A/B/C genotype from its curated reference labels."""
    return {str(sample): str(group["hla"].iloc[0]).split(";") for sample, group in gt.groupby("sample")}


def join_mirror_predictions(
    attributed: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Pair a fixed search cohort with its top-beam predictions by prepared entry.

    Parameters
    ----------
    attributed : pd.DataFrame
        Reference PSMs eligible for the allele's motif.
    predictions : pd.DataFrame
        Top-beam predictions with explicit emission and validity flags.

    Returns
    -------
    pd.DataFrame
        All eligible PSMs with their predicted backbone and usability flag.
    dict[str, int]
        Counts of eligible PSMs, missing predictions, abstentions and invalid emissions.
    """
    columns = [*ENTRY_KEYS, "pep_pred", "emitted", "valid"]
    joined = attributed.merge(predictions[columns], on=ENTRY_KEYS, how="left", validate="one_to_one")
    present = joined["emitted"].notna()
    emitted = joined["emitted"].to_numpy(dtype=bool, na_value=False)
    valid = joined["valid"].to_numpy(dtype=bool, na_value=False)
    joined["prediction_usable"] = emitted & valid
    return joined, {
        "n_eligible": len(attributed),
        "n_missing_prediction": int((~present).sum()),
        "n_abstained": int((present & ~emitted).sum()),
        "n_invalid_prediction": int((emitted & ~valid).sum()),
    }


_L_IDX = AA_TO_IDX["L"]
_I_IDX = AA_TO_IDX["I"]
_NON_L_IDX = [i for i in range(len(AMINO_ACIDS)) if i != _L_IDX]


def merge_il(matrix: np.ndarray) -> np.ndarray:
    """Combine leucine frequencies into isoleucine and zero the L column in a copy.

    Apply this I/L convention to both motif matrices before comparing them.

    Parameters
    ----------
    matrix : np.ndarray
        Position matrix of shape ``(length, 20)`` with amino acids ordered as
        :data:`AMINO_ACIDS`.

    Returns
    -------
    np.ndarray
        A copy with the L column added into I and then set to zero.

    Example
    -------
    >>> import numpy as np
    >>> from experiments.immunopeptidomics.shared.motifs import merge_il, AA_TO_IDX
    >>> m = np.zeros((1, 20))
    >>> m[0, AA_TO_IDX["L"]] = 0.3
    >>> m[0, AA_TO_IDX["I"]] = 0.1
    >>> merged = merge_il(m)
    >>> bool(merged[0, AA_TO_IDX["L"]] == 0.0), round(float(merged[0, AA_TO_IDX["I"]]), 3)
    (True, 0.4)
    """
    merged = np.array(matrix, dtype=float, copy=True)
    merged[:, _I_IDX] += merged[:, _L_IDX]
    merged[:, _L_IDX] = 0.0
    return merged


def _position_information(reference_row: np.ndarray) -> float:
    positive = reference_row > 0
    return float(np.log2(len(AMINO_ACIDS)) + np.sum(reference_row[positive] * np.log2(reference_row[positive])))


def _position_similarity(observed_row: np.ndarray, reference_row: np.ndarray) -> tuple[float, float]:
    observed = observed_row[_NON_L_IDX]
    reference = reference_row[_NON_L_IDX]
    rho, _pvalue = spearmanr(observed, reference)
    if not np.isfinite(rho):
        # spearmanr returns NaN when a 19-vector is constant (no rank variation).
        # Treat a degenerate position as "no monotonic agreement" rather than
        # poisoning the aggregate.
        rho = 0.0
    jsd = jensenshannon(observed, reference, base=2)
    return float(rho), float(jsd)


def ic_weighted_similarity(observed: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Return the IC-weighted (Spearman r, JS distance) between two matrices.

    Used by paired mirror logos to compare their aligned binding-core matrices.

    Parameters
    ----------
    observed, reference : np.ndarray
        Probability matrices of shape ``(length, 20)``.

    Returns
    -------
    tuple of float
        ``(spearman_ic, jsd_ic)``.
    """
    n_positions = observed.shape[0]
    if reference.shape[0] != n_positions:
        raise ValueError(f"position mismatch: observed {n_positions} vs reference {reference.shape[0]}")
    observed = merge_il(observed)
    reference = merge_il(reference)
    spearmans = np.empty(n_positions)
    jsds = np.empty(n_positions)
    information = np.empty(n_positions)
    for position in range(n_positions):
        rho, jsd = _position_similarity(observed[position], reference[position])
        spearmans[position] = rho
        jsds[position] = jsd
        information[position] = _position_information(reference[position])
    if information.sum() > 0:
        weights = information / information.sum()
        return float(np.sum(weights * spearmans)), float(np.sum(weights * jsds))
    return float(spearmans.mean()), float(jsds.mean())
