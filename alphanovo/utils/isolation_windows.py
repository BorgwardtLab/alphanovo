"""Utilities for precursor isolation-window bounds."""

from __future__ import annotations

import torch
from alphabase.constants.atom import MASS_ISOTOPE

ISOLATION_WINDOW_COLUMNS: tuple[str, str, str] = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)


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
        fixed_offsets = torch.full_like(precursor_mzs, half_width)
        return precursor_mzs, fixed_offsets, fixed_offsets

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
    isotope_error_range: tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    repeat_interleave: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute isotope-adjusted precursor isolation-window bounds.

    Parameters
    ----------
    precursors : torch.Tensor
        Precursor tensor with at least ``[neutral_mass, charge, precursor_mz]``.
    isolation_windows : torch.Tensor | None
        Optional per-spectrum window tensor with columns
        ``[target_mz, lower_offset, upper_offset]``. ``None`` or NaN rows fall back to the
        fixed ``isolation_window_width`` window centred on the precursor m/z.
    isolation_window_width : float
        Full fixed isolation-window width in m/z units.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range to consider.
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
    if precursors.dim() != 2 or precursors.size(1) < 3:
        raise ValueError("precursors must have shape (batch_size, >=3).")
    if repeat_interleave < 1:
        raise ValueError("repeat_interleave must be at least 1.")
    if isolation_window_width < 0:
        raise ValueError("isolation_window_width must be non-negative.")

    base_batch_size = precursors.size(0)
    charges = precursors[:, 1].to(device=device, dtype=dtype)
    if (charges <= 0).any().item():
        raise ValueError("precursor charges must be positive.")

    precursor_mzs = precursors[:, 2].to(device=device, dtype=dtype)
    half_width = float(isolation_window_width) / 2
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
