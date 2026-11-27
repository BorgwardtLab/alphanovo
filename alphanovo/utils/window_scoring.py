"""Torch-dependent isolation-window validation and precursor-bound computation.

Holds the tensor-level isolation-window validator and the isotope-adjusted precursor
bound computation used during decoding, constraint masking, and metric scoring.

This module is deliberately kept separate from :mod:`alphanovo.utils.window_metadata` so that
pyarrow/pandas consumers of the metadata helpers there stay free of a torch import.
"""

import math

import torch
from alphabase.constants.atom import MASS_ISOTOPE

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing


def validate_isolation_window_tensor(isolation_windows: torch.Tensor, *, expected_rows: int | None = None) -> None:
    """Validate a per-spectrum isolation-window tensor before scoring.

    Enforces the value contract at the shared scoring chokepoint so every caller
    (constraints, greedy and beam decoding, metrics, external evaluation, and direct
    inference calls) is protected even when the dataset collator is bypassed. NaN
    windows would otherwise propagate into the m/z bounds and silently disable token
    masking, penalize every beam, and mark every affected spectrum as a non-match.

    Parameters
    ----------
    isolation_windows : torch.Tensor
        Tensor of shape ``(num_spectra, 3)`` with columns
        ``[target_mz, lower_offset, upper_offset]``.
    expected_rows : int | None, optional
        When provided, the number of rows the tensor must have.

    Raises
    ------
    IsolationWindowMissing
        If the tensor contains NaN values (a missing or partial per-spectrum window).
    IsolationWindowInvalid
        If the tensor has the wrong shape, contains infinite values, has a non-positive
        target or lower edge, or contains negative offsets.
    """
    if isolation_windows.dim() != 2 or isolation_windows.size(1) != 3:
        raise IsolationWindowInvalid(
            "isolation_windows must have shape (num_spectra, 3) with [target_mz, lower_offset, upper_offset]."
        )
    if expected_rows is not None and isolation_windows.size(0) != expected_rows:
        raise IsolationWindowInvalid(
            f"isolation_windows must have {expected_rows} rows, got {isolation_windows.size(0)}."
        )
    if torch.isnan(isolation_windows).any():
        raise IsolationWindowMissing(
            "isolation_windows must not contain NaN values. "
            "Provide a complete isolation window for every spectrum or use precursor_match_mode='ppm'."
        )
    if torch.isinf(isolation_windows).any():
        raise IsolationWindowInvalid("isolation_windows must not contain infinite values.")
    if (isolation_windows[:, 0] <= 0).any():
        raise IsolationWindowInvalid("Isolation-window target m/z must be positive.")
    if (isolation_windows[:, 1:] < 0).any():
        raise IsolationWindowInvalid("isolation-window offsets must be non-negative.")
    if (isolation_windows[:, 0] - isolation_windows[:, 1] <= 0).any():
        raise IsolationWindowInvalid("Isolation-window lower edge must be positive.")


def compute_isotope_adjusted_precursor_bounds(  # noqa: PLR0913
    precursors: torch.Tensor,
    isolation_windows: torch.Tensor | None,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    precursor_match_mode: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    repeat_interleave: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute isotope-adjusted precursor matching bounds for an ablation mode.

    Parameters
    ----------
    precursors : torch.Tensor
        Precursor tensor with at least ``[neutral_mass, charge, precursor_mz]``.
    isolation_windows : torch.Tensor | None
        Per-spectrum window tensor with columns
        ``[target_mz, lower_offset, upper_offset]``; ignored for ``'ppm'``.
    precursor_mass_tol : float
        Ppm tolerance used by ``precursor_match_mode='ppm'``.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range to consider.
    precursor_match_mode : str
        One of ``'ppm'`` or ``'window'``. ``'window'`` uses the per-spectrum
        isolation window and requires a complete window for every spectrum.
    device : torch.device
        Device for returned tensors.
    dtype : torch.dtype
        Floating-point dtype for returned tensors.
    repeat_interleave : int, optional
        Number of times to repeat each spectrum, for beam dimensions.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Lower and upper m/z bounds with shape
        ``(batch_size * repeat_interleave, num_isotope_errors)``.

    Raises
    ------
    IsolationWindowMissing
        In ``'window'`` mode, when no isolation windows are available or the tensor
        contains NaN rows.
    IsolationWindowInvalid
        In ``'window'`` mode, when the isolation-window tensor has the wrong shape or
        contains infinite or negative offset values.
    """
    if precursors.dim() != 2 or precursors.size(1) < 3:
        raise ValueError("precursors must have shape (batch_size, >=3).")
    if repeat_interleave < 1:
        raise ValueError("repeat_interleave must be at least 1.")
    if not math.isfinite(precursor_mass_tol) or precursor_mass_tol < 0:
        raise ValueError("precursor_mass_tol must be finite and non-negative.")
    if (
        len(isotope_error_range) != 2
        or any(not isinstance(value, int) or isinstance(value, bool) for value in isotope_error_range)
        or isotope_error_range[0] > isotope_error_range[1]
    ):
        raise ValueError("isotope_error_range must contain two integers in ascending order.")

    base_batch_size = precursors.size(0)

    charges = precursors[:, 1].to(device=device, dtype=dtype)
    precursor_mzs = precursors[:, 2].to(device=device, dtype=dtype)
    if not torch.isfinite(charges).all() or (charges <= 0).any():
        raise ValueError("Precursor charges must be finite and positive.")
    if not torch.isfinite(precursor_mzs).all() or (precursor_mzs <= 0).any():
        raise ValueError("Precursor m/z values must be finite and positive.")

    if precursor_match_mode == "ppm":
        tolerance_mz = precursor_mzs * float(precursor_mass_tol) * 1e-6
        center_mzs, lower_offsets, upper_offsets = precursor_mzs, tolerance_mz, tolerance_mz
    elif precursor_match_mode == "window":
        if isolation_windows is None:
            raise IsolationWindowMissing(
                "precursor_match_mode='window' but no isolation windows are available. "
                "Provide per-spectrum isolation windows or use precursor_match_mode='ppm'."
            )
        validate_isolation_window_tensor(isolation_windows, expected_rows=base_batch_size)
        windows = isolation_windows.to(device=device, dtype=dtype)
        center_mzs, lower_offsets, upper_offsets = windows[:, 0], windows[:, 1], windows[:, 2]
    else:
        raise ValueError(f"precursor_match_mode must be one of ('ppm', 'window'), got {precursor_match_mode!r}.")

    charges = charges.repeat_interleave(repeat_interleave)
    center_mzs = center_mzs.repeat_interleave(repeat_interleave)
    lower_offsets = lower_offsets.repeat_interleave(repeat_interleave)
    upper_offsets = upper_offsets.repeat_interleave(repeat_interleave)

    isotopes = torch.arange(isotope_error_range[0], isotope_error_range[1] + 1, device=device, dtype=dtype)
    isotope_mass = torch.tensor(float(MASS_ISOTOPE), device=device, dtype=dtype)
    isotope_adjusted_centers = center_mzs[:, None] - isotopes[None, :] * isotope_mass / charges[:, None]
    return isotope_adjusted_centers - lower_offsets[:, None], isotope_adjusted_centers + upper_offsets[:, None]
