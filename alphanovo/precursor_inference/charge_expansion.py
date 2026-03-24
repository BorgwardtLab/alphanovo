"""Fragment m/z expansion for charge-agnostic inference."""

from collections.abc import Sequence

import numpy as np
from alphabase.constants.atom import MASS_PROTON


def expand_fragments_to_charge_hypotheses(
    mz: np.ndarray,
    intensity: np.ndarray,
    charge_hypotheses: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Expand fragment peaks into +1 equivalents for charge hypotheses.

    This uses only the observed m/z and intensity values. For each observed
    peak and each hypothesized fragment charge ``z_frag``, a +1-equivalent
    m/z is computed as:

    ``m_plus1 = mz_obs * z_frag - (z_frag - 1) * MASS_PROTON``

    Parameters
    ----------
    mz : np.ndarray
        Observed fragment m/z values.
    intensity : np.ndarray
        Observed fragment intensities (same length as ``mz``).
    charge_hypotheses : Sequence[int]
        Iterable of fragment charge hypotheses (e.g., ``(1, 2, 3)``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Expanded ``mz`` and ``intensity`` arrays. Intensities are repeated
        for each hypothesis without scaling.

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.precursor_inference.charge_expansion import (
    ...     expand_fragments_to_charge_hypotheses,
    ... )
    >>> mz = np.array([100.0], dtype=np.float64)
    >>> intensity = np.array([10.0], dtype=np.float64)
    >>> expanded_mz, expanded_int = expand_fragments_to_charge_hypotheses(
    ...     mz, intensity, (1, 2)
    ... )
    >>> expanded_mz.round(6)
    array([100.      , 198.992724])
    >>> expanded_int
    array([10., 10.])
    """
    if mz.shape != intensity.shape:
        raise ValueError("mz and intensity must have the same shape")

    charges = np.asarray(charge_hypotheses, dtype=np.int64)
    if charges.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    if np.any(charges < 1):
        raise ValueError("charge_hypotheses must be >= 1")

    if mz.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    mz = mz.astype(np.float64, copy=False)
    intensity = intensity.astype(np.float64, copy=False)

    expanded_mz = mz[:, None] * charges[None, :] - (charges[None, :] - 1) * MASS_PROTON
    expanded_mz = expanded_mz.reshape(-1)

    expanded_intensity = np.repeat(intensity, charges.size)
    return expanded_mz, expanded_intensity
