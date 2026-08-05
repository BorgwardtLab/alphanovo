"""Precursor mass-error features for competed PSMs.

The observed precursor m/z and charge come from the source spectrum HDF; the theoretical mass
comes from the predicted sequence via alphabase's residue table. Their difference in parts per
million is a classic proteomic discriminator, and it is the one feature here that runs *low*
for correct assignments — see ``separation.assess_separation`` for why direction is measured
rather than assumed.
"""

import numpy as np
from alphabase.constants.aa import AA_ASCII_MASS, MASS_H2O
from alphabase.constants.atom import MASS_PROTON

PPM_SCALE = 1e6

# A precursor outside this range is a parsing error rather than an unusual ion. Immunopeptides
# and tryptic peptides both sit at 1-6; the ceiling is a never-fires guard, not a filter.
CHARGE_MIN = 1
CHARGE_MAX = 10

# Kaleidoscope collapses I to L before searching (`search.normalize_il`). That is only safe for
# a mass calculation because the two residues are isobaric, which this asserts rather than
# assumes: if alphabase ever distinguished them, every ppm error here would silently skew.
assert AA_ASCII_MASS[ord("I")] == AA_ASCII_MASS[ord("L")], "I/L normalization must preserve peptide mass"


def peptide_neutral_masses(sequences: np.ndarray) -> np.ndarray:
    """Return monoisotopic neutral masses for unmodified peptide sequences.

    Sequences are summed in one pass over a single concatenated residue buffer rather than one
    lookup per peptide, so the cost is linear in total residues with no per-peptide overhead.

    Parameters
    ----------
    sequences : numpy.ndarray
        One-dimensional array of upper-case peptide strings.

    Returns
    -------
    numpy.ndarray
        Neutral monoisotopic mass per sequence, in daltons.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.precursor import peptide_neutral_masses
    >>> round(float(peptide_neutral_masses(np.array(["PEPTIDEK"]))[0]), 4)
    927.4549
    """
    assert sequences.ndim == 1, "sequences must be a one-dimensional array"
    if len(sequences) == 0:
        return np.zeros(0, dtype=float)
    lengths = np.fromiter((len(sequence) for sequence in sequences), dtype=np.int64, count=len(sequences))
    assert lengths.min() >= 1, "an empty peptide has no mass"
    codes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    assert len(codes) == int(lengths.sum()), "the residue buffer must cover every sequence exactly"
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    return np.add.reduceat(AA_ASCII_MASS[codes], starts) + MASS_H2O


def precursor_ppm_abs(
    sequences: np.ndarray,
    precursor_mz: np.ndarray,
    charge: np.ndarray,
) -> np.ndarray:
    """Return absolute precursor mass error in parts per million.

    Parameters
    ----------
    sequences : numpy.ndarray
        Predicted peptide sequences.
    precursor_mz : numpy.ndarray
        Observed precursor m/z from the spectrum HDF.
    charge : numpy.ndarray
        Observed precursor charge from the spectrum HDF.

    Returns
    -------
    numpy.ndarray
        Absolute ppm error per PSM. Non-finite inputs yield NaN rather than a spurious value.

    Raises
    ------
    ValueError
        If any charge falls outside ``CHARGE_MIN``..``CHARGE_MAX``.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.precursor import precursor_ppm_abs
    >>> ppm = precursor_ppm_abs(np.array(["PEPTIDEK"]), np.array([464.73474]), np.array([2]))
    >>> bool(ppm[0] < 0.1)
    True
    """
    assert len(sequences) == len(precursor_mz), "every sequence needs an observed precursor m/z"
    assert len(sequences) == len(charge), "every sequence needs an observed charge"
    charge_values = np.asarray(charge, dtype=float)
    finite_charge = np.isfinite(charge_values)
    if finite_charge.any():
        present = charge_values[finite_charge]
        if present.min() < CHARGE_MIN or present.max() > CHARGE_MAX:
            raise ValueError(
                f"precursor charge outside {CHARGE_MIN}..{CHARGE_MAX}: observed {present.min():g}..{present.max():g}"
            )
    observed = np.asarray(precursor_mz, dtype=float)
    # Neutral mass implied by the observation, so the comparison is mass-to-mass and does not
    # depend on which charge state the instrument happened to select.
    observed_neutral = (observed - MASS_PROTON) * charge_values
    theoretical = peptide_neutral_masses(sequences)
    assert len(theoretical) == len(observed_neutral), "mass arrays must stay aligned"
    with np.errstate(invalid="ignore", divide="ignore"):
        ppm = np.abs(observed_neutral - theoretical) / theoretical * PPM_SCALE
    return np.where(np.isfinite(ppm), ppm, np.nan)
