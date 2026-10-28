"""Paired HLA motif populations, I/L normalization, and mirror-logo similarity."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from experiments.benchmark.evaluation import ENTRY_KEYS

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# Included in descriptive motif-population metadata.
MOTIF_NORMALIZATION_VERSION = "il-folded-paired-populations-v2"


@dataclass
class MirrorPopulation:
    """Motifs plus a same-spectrum subset and explicit filtering denominators.

    ``search`` and ``prediction`` are independently retained populations, not paired.
    Only ``paired_search`` and ``paired_prediction`` have identical spectrum membership.
    Predictor-conditioned motif agreement is plausibility, not independent sequence correctness.
    """

    search: list[str]
    prediction: list[str]
    paired_search: list[str]
    paired_prediction: list[str]
    counts: dict[str, int | str | None]


def sample_alleles(gt: pd.DataFrame) -> dict[str, list[str]]:
    """Read each sample's A/B/C genotype from its curated reference labels."""
    return {str(sample): str(group["hla"].iloc[0]).split(";") for sample, group in gt.groupby("sample")}


def join_mirror_predictions(
    attributed: pd.DataFrame,
    predictions: pd.DataFrame,
    input_spectra: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, int | str | None]]:
    """Left-join a fixed search cohort, preserving absent, abstained and invalid outputs.

    Input availability is known only from an independently supplied spectrum manifest,
    never from the presence of prediction rows. Missing input is not an abstention.
    """
    keys = ENTRY_KEYS
    columns = [*keys, "pep_pred", *[c for c in ("emitted", "valid") if c in predictions]]
    joined = attributed.merge(predictions[columns], on=keys, how="left", validate="one_to_one", indicator=True)
    present = joined.pop("_merge").eq("both")
    counts: dict[str, int | str | None] = {
        "normalization_version": MOTIF_NORMALIZATION_VERSION,
        "n_eligible": len(attributed),
        "input_status": "unverified" if input_spectra is None else "supplied_manifest",
        "n_missing_input": None,
    }
    supplied = pd.Series(data=True, index=joined.index)
    if input_spectra is not None:
        universe = pd.MultiIndex.from_frame(input_spectra[keys].drop_duplicates())
        supplied = pd.Series(pd.MultiIndex.from_frame(joined[keys]).isin(universe), index=joined.index)
        counts["n_missing_input"] = int((~supplied).sum())
        if (present & ~supplied).any():
            raise ValueError("motif predictions include reference spectra absent from the supplied input manifest")
    peptide = joined["pep_pred"].fillna("")
    emitted = joined["emitted"].fillna(value=False).astype(bool) if "emitted" in joined else peptide.ne("")
    valid = (
        joined["valid"].fillna(value=False).astype(bool)
        if "valid" in joined
        else peptide.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+")
    )
    counts["n_missing_prediction"] = int((supplied & ~present).sum())
    counts["n_abstained"] = int((supplied & present & ~emitted).sum())
    counts["n_invalid_prediction"] = int((supplied & present & emitted & ~valid).sum())
    joined["prediction_usable"] = supplied & present & emitted & valid
    return joined, counts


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
