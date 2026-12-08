"""Alphabet-independent matching of peptide residue masses."""

from collections.abc import Sequence

import numpy as np


def mass_aa_match_count(
    target_masses: Sequence[float],
    prediction_masses: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> int:
    """Count aligned residues satisfying cumulative and individual mass tolerances.

    Adapted from InstaNovo's ``Metrics._novor_match`` [1]_ to accept
    precomputed residue masses. The mass-based comparison criterion was described
    by Ma [2]_; this implementation compares inclusive cumulative masses with
    exclusive tolerances.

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

    References
    ----------
    .. [1] InstaNovo, ``Metrics._novor_match``.
       https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L207-L230
    .. [2] Ma, B. (2015). Novor: Real-Time Peptide de Novo Sequencing Software.
       https://doi.org/10.1007/s13361-015-1204-0
    """
    matches = 0
    target_cumulative = np.cumsum(target_masses)
    prediction_cumulative = np.cumsum(prediction_masses)

    target_idx, prediction_idx = 0, 0
    while target_idx < len(target_masses) and prediction_idx < len(prediction_masses):
        if abs(target_cumulative[target_idx] - prediction_cumulative[prediction_idx]) < cum_mass_threshold:
            matches += int(abs(target_masses[target_idx] - prediction_masses[prediction_idx]) < ind_mass_threshold)
            target_idx += 1
            prediction_idx += 1
        elif prediction_cumulative[prediction_idx] > target_cumulative[target_idx]:
            target_idx += 1
        else:
            prediction_idx += 1
    return matches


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
