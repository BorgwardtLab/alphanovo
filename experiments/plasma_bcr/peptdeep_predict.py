"""AlphaPeptDeep MS2 prediction for the BCR-V mirror spectra.

Predicts b/y fragment intensities on the same alphabase fragment grid the SpecLib
already uses, so a predicted spectrum drops straight onto the observed annotation
by cleavage site (row ``j`` is cleavage site ``j+1`` for both b and y, columns in
``BY_COLS`` order). The SpecLibs do not store collision energy (``nce=0``), so the
NCE is calibrated per peptide by maximizing spectral-contrast-angle similarity to
the observed b/y intensities.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from peptdeep.pretrained_models import ModelManager

BY_COLS = ["b_z1", "b_z2", "y_z1", "y_z2"]


@lru_cache(maxsize=1)
def load_model(device: str = "cpu") -> ModelManager:
    """Load the pretrained generic MS2 model once per process.

    The pretrained weights download to ``~/peptdeep`` on first use, so the first
    call must run on a node with internet access (a login node, not a compute node).

    Parameters
    ----------
    device : str
        Torch device for inference (``"cpu"`` or ``"cuda"``).

    Returns
    -------
    peptdeep.pretrained_models.ModelManager
        Model manager with installed pretrained MS2/RT/CCS models loaded.
    """
    mgr = ModelManager(mask_modloss=True, device=device)
    mgr.load_installed_models()
    return mgr


def predict_by(
    precursors: pd.DataFrame, instrument: str, device: str = "cpu"
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Predict b/y m/z and intensity matrices for each precursor row.

    ``ModelManager.predict_all`` reorders precursors by length, so rows are realigned
    to the input order through an internal ``_uid`` column.

    Parameters
    ----------
    precursors : pandas.DataFrame
        One row per (peptide, NCE) to predict. Required columns: ``sequence``,
        ``mods``, ``mod_sites``, ``charge``, ``nce`` (alphabase-format mods, e.g.
        ``"Acetyl@Any_N-term"``; empty strings for unmodified peptides).
    instrument : str
        AlphaPeptDeep instrument key (e.g. ``"Lumos"``).
    device : str
        Torch device for inference.

    Returns
    -------
    mz : list of numpy.ndarray
        Theoretical b/y m/z matrices, shape ``(nAA - 1, 4)`` in ``BY_COLS`` order,
        aligned to the input row order.
    intensity : list of numpy.ndarray
        Predicted intensities on the same grid, each normalized to its precursor's
        base peak.

    Example
    -------
    >>> import pandas as pd
    >>> from peptdeep_predict import predict_by
    >>> df = pd.DataFrame(
    ...     {"sequence": ["MDWEK"], "mods": [""], "mod_sites": [""], "charge": [2], "nce": [30.0]}
    ... )
    >>> mz, intensity = predict_by(df, "Lumos")  # doctest: +SKIP
    >>> intensity[0].shape  # doctest: +SKIP
    (4, 4)
    """
    mgr = load_model(device)
    df = precursors.reset_index(drop=True).copy()
    df["instrument"] = instrument
    df["_uid"] = np.arange(len(df))
    res = mgr.predict_all(df, predict_items=["ms2"])
    pre = res["precursor_df"]
    if "_uid" not in pre.columns:
        raise RuntimeError("peptdeep dropped the _uid alignment column; cannot map predictions back to inputs")
    fmz = res["fragment_mz_df"][BY_COLS].to_numpy(np.float64)
    fint = res["fragment_intensity_df"][BY_COLS].to_numpy(np.float64)
    mz_by_uid: dict[int, np.ndarray] = {}
    int_by_uid: dict[int, np.ndarray] = {}
    for uid, start, stop in zip(pre["_uid"], pre["frag_start_idx"], pre["frag_stop_idx"]):
        mz_by_uid[int(uid)] = fmz[int(start) : int(stop)]
        int_by_uid[int(uid)] = fint[int(start) : int(stop)]
    mz = [mz_by_uid[i] for i in range(len(df))]
    intensity = [int_by_uid[i] for i in range(len(df))]
    return mz, intensity


def spectral_contrast_angle(observed: np.ndarray, predicted: np.ndarray) -> float:
    """Spectral-contrast-angle similarity between two aligned intensity grids.

    Returns 1.0 for identical spectra (up to scale) and 0.0 for orthogonal ones,
    following ``1 - 2 * arccos(cos) / pi``. Scale-invariant via cosine normalization,
    so raw observed intensities compare directly against normalized predictions.

    Parameters
    ----------
    observed, predicted : numpy.ndarray
        Intensity grids of equal shape (flattened before comparison).

    Returns
    -------
    float
        Similarity in ``[0, 1]``.
    """
    x = observed.ravel().astype(np.float64)
    y = predicted.ravel().astype(np.float64)
    nx = np.linalg.norm(x)
    ny = np.linalg.norm(y)
    if nx == 0.0 or ny == 0.0:
        return 0.0
    cos = float(np.clip(x @ y / (nx * ny), -1.0, 1.0))
    return 1.0 - 2.0 * np.arccos(cos) / np.pi


def calibrate_nce(
    sequence: str,
    mods: str,
    mod_sites: str,
    charge: int,
    observed_by: np.ndarray,
    nce_grid: list[float],
    instrument: str,
    device: str = "cpu",
) -> dict:
    """Pick the NCE whose predicted b/y spectrum best matches the observed one.

    Parameters
    ----------
    sequence : str
        Peptide sequence (de novo call; I/L are mass-equivalent for fragments).
    mods, mod_sites : str
        alphabase-format modifications and their sites (empty strings if none).
    charge : int
        Precursor charge.
    observed_by : numpy.ndarray
        Observed b/y intensity matrix, shape ``(nAA - 1, 4)`` in ``BY_COLS`` order.
    nce_grid : list of float
        Candidate normalized collision energies to search.
    instrument : str
        AlphaPeptDeep instrument key.
    device : str
        Torch device for inference.

    Returns
    -------
    dict
        ``{"nce", "similarity", "mz", "intensity"}`` for the best-matching NCE;
        ``mz`` and ``intensity`` are ``(nAA - 1, 4)`` arrays in ``BY_COLS`` order.
    """
    df = pd.DataFrame(
        {
            "sequence": [sequence] * len(nce_grid),
            "mods": [mods] * len(nce_grid),
            "mod_sites": [mod_sites] * len(nce_grid),
            "charge": [int(charge)] * len(nce_grid),
            "nce": [float(x) for x in nce_grid],
        }
    )
    mz, intensity = predict_by(df, instrument, device)
    sims = [spectral_contrast_angle(observed_by, pred) for pred in intensity]
    best = int(np.argmax(sims))
    return {"nce": float(nce_grid[best]), "similarity": float(sims[best]), "mz": mz[best], "intensity": intensity[best]}
