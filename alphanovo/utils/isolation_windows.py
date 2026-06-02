"""Utilities for precursor isolation-window bounds."""

from __future__ import annotations

from typing import Literal, cast

import torch
from alphabase.constants.atom import MASS_ISOTOPE

ISOLATION_WINDOW_COLUMNS: tuple[str, str, str] = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
PRECURSOR_MATCH_MODES: tuple[str, ...] = ("none", "ppm", "fixed_window", "per_spectrum_window")
PrecursorMatchMode = Literal["none", "ppm", "fixed_window", "per_spectrum_window"]


def validate_precursor_match_mode(mode: str) -> PrecursorMatchMode:
    """Validate and normalize precursor matching mode names."""
    if mode not in PRECURSOR_MATCH_MODES:
        raise ValueError(f"precursor_match_mode must be one of {PRECURSOR_MATCH_MODES}, got {mode!r}.")
    return cast("PrecursorMatchMode", mode)


def validate_isolation_window_completeness(present: set[str], *, where: str = "") -> bool:
    """Check that isolation-window metadata columns appear together.

    Parameters
    ----------
    present : set[str]
        Column names available in the source.
    where : str, optional
        Location description appended to the error message.

    Returns
    -------
    bool
        ``True`` when all three isolation-window columns are present, ``False``
        when none are.

    Raises
    ------
    ValueError
        If only a strict, non-empty subset of the columns is present.
    """
    expected = set(ISOLATION_WINDOW_COLUMNS)
    available = present & expected
    if not available:
        return False
    if available != expected:
        location = f" in {where}" if where else ""
        raise ValueError(
            f"Isolation-window metadata columns must be present together{location}: {list(ISOLATION_WINDOW_COLUMNS)}"
        )
    return True


def _validate_common_inputs(
    precursors: torch.Tensor,
    isolation_window_width: float,
    precursor_mass_tol: float,
    repeat_interleave: int,
    mode: PrecursorMatchMode,
) -> None:
    if mode == "none":
        raise ValueError("precursor_match_mode='none' does not define precursor matching bounds.")
    if precursors.dim() != 2 or precursors.size(1) < 3:
        raise ValueError("precursors must have shape (batch_size, >=3).")
    if repeat_interleave < 1:
        raise ValueError("repeat_interleave must be at least 1.")
    if isolation_window_width < 0:
        raise ValueError("isolation_window_width must be non-negative.")
    if precursor_mass_tol < 0:
        raise ValueError("precursor_mass_tol must be non-negative.")


def _fixed_window_centers_offsets(
    precursor_mzs: torch.Tensor,
    half_width: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    center_mzs = precursor_mzs
    lower_offsets = torch.full_like(center_mzs, half_width)
    upper_offsets = torch.full_like(center_mzs, half_width)
    return center_mzs, lower_offsets, upper_offsets


def _ppm_centers_offsets(  # noqa: PLR0913
    precursors: torch.Tensor,
    precursor_mzs: torch.Tensor,
    charges: torch.Tensor,
    precursor_mass_tol: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    precursor_masses = precursors[:, 0].to(device=device, dtype=dtype)
    if (precursor_masses <= 0).any().item():
        raise ValueError("precursor neutral masses must be positive for ppm precursor matching.")
    tolerance_mz = precursor_masses * float(precursor_mass_tol) * 1e-6 / charges
    return precursor_mzs, tolerance_mz, tolerance_mz


def _per_spectrum_window_centers_offsets(  # noqa: PLR0913
    isolation_windows: torch.Tensor | None,
    precursor_mzs: torch.Tensor,
    half_width: float,
    base_batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isolation_windows is None:
        return _fixed_window_centers_offsets(precursor_mzs, half_width)

    if isolation_windows.shape != (base_batch_size, 3):
        raise ValueError(
            "isolation_windows must have shape (batch_size, 3) with [target_mz, lower_offset, upper_offset]."
        )
    windows = isolation_windows.to(device=device, dtype=dtype)
    nan_mask = torch.isnan(windows)
    missing_rows = nan_mask.all(dim=1)
    partial_rows = nan_mask.any(dim=1) & ~missing_rows
    if partial_rows.any().item():
        raise ValueError("isolation window rows must be fully specified or fully missing.")
    if torch.isinf(windows).any().item():
        raise ValueError("isolation_windows must not contain infinite values.")

    finite_rows = ~missing_rows
    if finite_rows.any().item() and (windows[finite_rows, 1:] < 0).any().item():
        raise ValueError("isolation window offsets must be non-negative.")

    fallback_offsets = torch.full_like(precursor_mzs, half_width)
    center_mzs = torch.where(missing_rows, precursor_mzs, windows[:, 0])
    lower_offsets = torch.where(missing_rows, fallback_offsets, windows[:, 1])
    upper_offsets = torch.where(missing_rows, fallback_offsets, windows[:, 2])
    return center_mzs, lower_offsets, upper_offsets


def _isotope_adjusted_bounds(  # noqa: PLR0913
    center_mzs: torch.Tensor,
    lower_offsets: torch.Tensor,
    upper_offsets: torch.Tensor,
    charges: torch.Tensor,
    isotope_error_range: tuple[int, int],
    repeat_interleave: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    charges = charges.repeat_interleave(repeat_interleave)
    center_mzs = center_mzs.repeat_interleave(repeat_interleave)
    lower_offsets = lower_offsets.repeat_interleave(repeat_interleave)
    upper_offsets = upper_offsets.repeat_interleave(repeat_interleave)

    isotopes = torch.arange(
        isotope_error_range[0],
        isotope_error_range[1] + 1,
        device=device,
        dtype=dtype,
    )
    isotope_mass = torch.tensor(float(MASS_ISOTOPE), device=device, dtype=dtype)
    isotope_adjusted_centers = center_mzs[:, None] - isotopes[None, :] * isotope_mass / charges[:, None]
    return isotope_adjusted_centers - lower_offsets[:, None], isotope_adjusted_centers + upper_offsets[:, None]


def compute_isotope_adjusted_precursor_bounds(  # noqa: PLR0913
    precursors: torch.Tensor,
    isolation_windows: torch.Tensor | None,
    isolation_window_width: float,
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
        Optional per-spectrum window tensor with columns
        ``[target_mz, lower_offset, upper_offset]``.
    isolation_window_width : float
        Full fixed isolation-window width in m/z units.
    precursor_mass_tol : float
        Ppm tolerance used by ``precursor_match_mode='ppm'``.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range to consider.
    precursor_match_mode : str
        One of ``'ppm'``, ``'fixed_window'``, or ``'per_spectrum_window'``.
        ``'none'`` has no finite bounds and should be handled by callers.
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
    """
    mode = validate_precursor_match_mode(precursor_match_mode)
    _validate_common_inputs(precursors, isolation_window_width, precursor_mass_tol, repeat_interleave, mode)

    base_batch_size = precursors.size(0)
    charges = precursors[:, 1].to(device=device, dtype=dtype)
    if (charges <= 0).any().item():
        raise ValueError("precursor charges must be positive.")

    precursor_mzs = precursors[:, 2].to(device=device, dtype=dtype)
    half_width = float(isolation_window_width) / 2

    if mode == "ppm":
        center_mzs, lower_offsets, upper_offsets = _ppm_centers_offsets(
            precursors,
            precursor_mzs,
            charges,
            precursor_mass_tol,
            device=device,
            dtype=dtype,
        )
    elif mode == "fixed_window":
        center_mzs, lower_offsets, upper_offsets = _fixed_window_centers_offsets(precursor_mzs, half_width)
    else:
        center_mzs, lower_offsets, upper_offsets = _per_spectrum_window_centers_offsets(
            isolation_windows,
            precursor_mzs,
            half_width,
            base_batch_size,
            device=device,
            dtype=dtype,
        )

    return _isotope_adjusted_bounds(
        center_mzs,
        lower_offsets,
        upper_offsets,
        charges,
        isotope_error_range,
        repeat_interleave,
        device=device,
        dtype=dtype,
    )
