"""Alphabet-independent residue-mass precision and recall.

Inputs contain one mass per residue, with terminal modifications folded into
adjacent residues. Known masses need not belong to a model vocabulary. Empty
predictions are abstentions; unresolved emitted residues retain NaN masses and
contribute to precision denominators. NaN cumulative masses cannot match, so
resolved prefixes can receive partial credit before an unresolved residue.

The default 0.1 Da individual-residue tolerance accepts near-isobaric
substitutions, including Q/K and oxidized M/F. Folding terminal deltas into
adjacent residues also permits N-terminal acetyl-A/L (or I) and acetyl-G/V.
Peptide matches establish residue-mass agreement, not sequence identity or
modification chemistry.

This module covers amino-acid and peptide precision/recall only. Confidence
curves, AUC, recall-at-FDR, precursor metrics and token metrics retain their
existing interfaces in ``alphanovo.utils.metrics``.
"""

from collections.abc import Sequence
from typing import overload

import numpy as np
import torch

type _Count = float | torch.Tensor | np.ndarray


def novor_matched_residues(
    masses_targ: Sequence[float], masses_pred: Sequence[float], cum_mass_threshold: float, ind_mass_threshold: float
) -> np.ndarray:
    """Mark the predicted residues that match the reference with the Novor method.

    Both peptides are walked from the N-terminus. Where their cumulative masses agree, the predicted residue
    matches if its own mass also agrees with the reference residue.

    Adapted from InstaNovo's ``Metrics._novor_match`` [1]_ to accept precomputed residue masses. The
    mass-based comparison criterion was described by Ma [2]_; this implementation compares inclusive
    cumulative masses with exclusive tolerances.

    Parameters
    ----------
    masses_targ, masses_pred : Sequence[float]
        Residue masses of the reference and of the predicted peptide, with terminal modifications folded in.
        Unknown predicted residues retain nonfinite masses.
    cum_mass_threshold : float
        Exclusive tolerance in Da for two positions to align by cumulative mass.
    ind_mass_threshold : float
        Exclusive tolerance in Da for aligned residues to match.

    Returns
    -------
    np.ndarray
        Whether each predicted residue matches, shape ``(len(masses_pred),)``.

    References
    ----------
    .. [1] InstaNovo, ``Metrics._novor_match``.
       https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L207-L230
    .. [2] Ma, B. (2015). Novor: Real-Time Peptide de Novo Sequencing Software.
       https://doi.org/10.1007/s13361-015-1204-0
    """
    matched = np.zeros(len(masses_pred), dtype=bool)
    cum_mass_targ = np.cumsum(masses_targ)
    cum_mass_pred = np.cumsum(masses_pred)

    i, j = 0, 0
    while i < len(masses_targ) and j < len(masses_pred):
        if abs(cum_mass_targ[i] - cum_mass_pred[j]) < cum_mass_threshold:
            matched[j] = abs(masses_targ[i] - masses_pred[j]) < ind_mass_threshold
            i += 1
            j += 1
        elif cum_mass_pred[j] > cum_mass_targ[i]:
            i += 1
        else:
            j += 1
    return matched


def mass_aa_match_count(
    target_masses: Sequence[float],
    prediction_masses: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> int:
    """Count the predicted residues that :func:`novor_matched_residues` marks as matching.

    Parameters
    ----------
    target_masses : Sequence[float]
        Reference residue masses with terminal modifications folded in.
    prediction_masses : Sequence[float]
        Predicted residue masses. Unknown residues retain nonfinite masses.
    cum_mass_threshold : float
        Exclusive tolerance in Da for aligned cumulative masses.
    ind_mass_threshold : float
        Exclusive tolerance in Da for individual aligned residue masses.

    Returns
    -------
    int
        Number of aligned residues satisfying both mass tolerances.
    """
    return int(novor_matched_residues(target_masses, prediction_masses, cum_mass_threshold, ind_mass_threshold).sum())


def mass_peptide_match(
    target_masses: Sequence[float],
    prediction_masses: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> bool:
    """Compare peptides using :func:`mass_aa_match_count`.

    Adapted from InstaNovo's ``Metrics._get_peptide_matches`` [1]_, with
    explicit rejection of empty peptides.

    Parameters
    ----------
    target_masses : collections.abc.Sequence[float]
        Amino-acid masses for the target peptide.
    prediction_masses : collections.abc.Sequence[float]
        Amino-acid masses for the predicted peptide.
    cum_mass_threshold : float, default=0.5
        Exclusive tolerance in Daltons for cumulative-mass alignment.
    ind_mass_threshold : float, default=0.1
        Exclusive tolerance in Daltons for an aligned amino-acid match.

    Returns
    -------
    bool
        ``True`` when both non-empty peptides have equal length and every
        amino acid matches under :func:`mass_aa_match_count`.

    References
    ----------
    .. [1] InstaNovo, ``Metrics._get_peptide_matches``.
       https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L232-L245
    """
    if len(target_masses) == 0 or len(target_masses) != len(prediction_masses):
        return False
    return len(target_masses) == mass_aa_match_count(
        target_masses,
        prediction_masses,
        cum_mass_threshold=cum_mass_threshold,
        ind_mass_threshold=ind_mass_threshold,
    )


def mass_match_counts(
    targets: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> dict[str, np.ndarray]:
    """Count residue and peptide matches for each paired spectrum.

    Residue alignment uses :func:`mass_aa_match_count`.

    Parameters
    ----------
    targets, predictions : Sequence[Sequence[float]]
        Paired reference and prediction residue masses in spectrum order.
        Batches must have equal lengths. Terminal deltas are already folded
        into adjacent residues; unresolved emitted residues use NaN.
    cum_mass_threshold : float, default=0.5
        Exclusive cumulative mass tolerance in Da.
    ind_mass_threshold : float, default=0.1
        Exclusive individual residue mass tolerance in Da.

    Returns
    -------
    dict[str, numpy.ndarray]
        Integer vectors, one count per spectrum: ``aa_target``,
        ``aa_predicted``, ``aa_matched``, ``pep_target``, ``pep_emitted`` and
        ``pep_matched``. Each reference spectrum contributes one target
        peptide, even if its residue sequence is empty. Empty peptides never
        match. Every emitted residue, including NaN, contributes to precision.

    Raises
    ------
    ValueError
        If reference and prediction batches have different lengths.

    References
    ----------
    Adapted from InstaNovo's ``Metrics.compute_precision_recall`` for
    per-spectrum counts and explicit masses:
    https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L69-L127
    """
    if len(targets) != len(predictions):
        raise ValueError("Reference and prediction batches must have equal lengths")
    counts = {
        name: np.zeros(len(targets), dtype=np.int64)
        for name in ("aa_target", "aa_predicted", "aa_matched", "pep_target", "pep_emitted", "pep_matched")
    }
    for index, (target, prediction) in enumerate(zip(targets, predictions, strict=True)):
        aa_target, aa_predicted = len(target), len(prediction)
        aa_matched = mass_aa_match_count(
            target,
            prediction,
            cum_mass_threshold=cum_mass_threshold,
            ind_mass_threshold=ind_mass_threshold,
        )
        assert 0 <= aa_matched <= min(aa_target, aa_predicted)
        counts["aa_target"][index] = aa_target
        counts["aa_predicted"][index] = aa_predicted
        counts["aa_matched"][index] = aa_matched
        counts["pep_target"][index] = 1
        counts["pep_emitted"][index] = int(aa_predicted > 0)
        counts["pep_matched"][index] = int(aa_predicted > 0 and aa_target == aa_predicted == aa_matched)
    return counts


@overload
def population_precision_recall(*, target: float, emitted: float, matched: float) -> tuple[float, float]: ...


@overload
def population_precision_recall(
    *, target: torch.Tensor, emitted: torch.Tensor, matched: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def population_precision_recall(
    *, target: np.ndarray, emitted: np.ndarray, matched: np.ndarray
) -> tuple[np.ndarray, np.ndarray]: ...


def population_precision_recall(*, target: _Count, emitted: _Count, matched: _Count) -> tuple[_Count, _Count]:
    """Compute precision and recall for one peptide or residue population.

    Parameters
    ----------
    target, emitted, matched : float, torch.Tensor or numpy.ndarray
        Reference, emitted and matched counts with the same type and shape.

    Returns
    -------
    tuple
        Precision and recall. Both are NaN for an empty reference population.
        With a positive reference count and no emissions, precision is one.
    """
    has_target = target != 0
    if isinstance(target, torch.Tensor):
        precision = torch.where(emitted != 0, matched / emitted, 1.0)
        return torch.where(has_target, precision, np.nan), torch.where(has_target, matched / target, np.nan)
    if isinstance(target, np.ndarray):
        precision = np.where(has_target, 1.0, np.nan)
        np.divide(matched, emitted, out=precision, where=has_target & (emitted != 0))
        recall = np.divide(matched, target, out=np.full(target.shape, np.nan), where=has_target)
        return precision, recall
    if not has_target:
        return np.nan, np.nan
    return (matched / emitted if emitted else 1.0), matched / target


def precision_recall_from_counts[Count: (float, torch.Tensor, np.ndarray)](  # noqa: PLR0913 - explicit population counts
    *,
    aa_target: Count,
    aa_predicted: Count,
    aa_matched: Count,
    pep_target: Count,
    pep_emitted: Count,
    pep_matched: Count,
) -> dict[str, Count]:
    """Reduce aggregated residue and peptide counts to precision/recall.

    Parameters
    ----------
    aa_target, aa_predicted, aa_matched : float, torch.Tensor or numpy.ndarray
        Reference, emitted and matched residue counts summed over spectra.
    pep_target, pep_emitted, pep_matched : float, torch.Tensor or numpy.ndarray
        Reference, emitted and matched peptide counts summed over spectra.
        All counts must use the same nonnegative spectrum weights. Tensor
        counts must be scalar states on the same device. NumPy arrays contain
        aligned populations or bootstrap replicates with matching shapes.

    Returns
    -------
    dict[str, float, torch.Tensor or numpy.ndarray]
        ``aa_prec``, ``aa_recall``, ``pep_recall`` and ``pep_precision``.
        Both rates are NaN when their reference denominator is zero. With
        references but no emissions, precision is one. Tensor ratios retain
        their device. NumPy inputs produce float64 arrays without division by zero.

    Examples
    --------
    >>> from alphanovo.utils.mass_metrics import precision_recall_from_counts
    >>> precision_recall_from_counts(
    ...     aa_target=0, aa_predicted=0, aa_matched=0, pep_target=1, pep_emitted=0, pep_matched=0
    ... )
    {'aa_prec': nan, 'aa_recall': nan, 'pep_recall': 0.0, 'pep_precision': 1.0}
    """
    aa_precision, aa_recall = population_precision_recall(target=aa_target, emitted=aa_predicted, matched=aa_matched)
    pep_precision, pep_recall = population_precision_recall(target=pep_target, emitted=pep_emitted, matched=pep_matched)
    return {"aa_prec": aa_precision, "aa_recall": aa_recall, "pep_recall": pep_recall, "pep_precision": pep_precision}


def mass_precision_recall(
    targets: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> dict[str, float]:
    """Compute amino-acid and peptide precision/recall from residue masses.

    Parameters
    ----------
    targets, predictions : Sequence[Sequence[float]]
        Paired reference and prediction residue masses, one sequence per
        spectrum. Batches must have equal lengths. Known masses are scored
        directly without vocabulary checks. Terminal deltas are folded into
        adjacent residues. Empty predictions abstain; emitted NaNs remain
        in precision denominators. Confidence does not gate raw accuracy.
    cum_mass_threshold : float, default=0.5
        Exclusive cumulative mass tolerance in Da.
    ind_mass_threshold : float, default=0.1
        Exclusive individual residue mass tolerance in Da.

    Returns
    -------
    dict[str, float]
        ``aa_prec``, ``aa_recall``, ``pep_recall`` and ``pep_precision``.
        Recall includes every reference spectrum and residue. Precision
        includes every emitted peptide and residue. An empty reference
        denominator gives NaN for both rates. With references but no
        emissions, precision is one.

    Raises
    ------
    ValueError
        If reference and prediction batches have different lengths.

    Examples
    --------
    >>> from alphanovo.utils.mass_metrics import mass_precision_recall
    >>> mass_precision_recall([[345.678], [345.678]], [[345.678], []])
    {'aa_prec': 1.0, 'aa_recall': 0.5, 'pep_recall': 0.5, 'pep_precision': 1.0}
    """
    counts = mass_match_counts(
        targets,
        predictions,
        cum_mass_threshold=cum_mass_threshold,
        ind_mass_threshold=ind_mass_threshold,
    )
    return precision_recall_from_counts(**{name: int(values.sum()) for name, values in counts.items()})
