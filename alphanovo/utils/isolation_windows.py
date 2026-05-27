"""Utilities for precursor isolation-window bounds."""

from __future__ import annotations

import torch
from alphabase.constants.atom import MASS_ISOTOPE

ISOLATION_WINDOW_COLUMNS: tuple[str, str, str] = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)


def compute_isotope_adjusted_isolation_bounds(  # noqa: PLR0913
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
        ``[target_mz, lower_offset, upper_offset]``. Offsets are m/z distances
        from the target m/z. When ``None``, a fixed symmetric window centered on
        ``precursors[:, 2]`` is used.
    isolation_window_width : float
        Full fixed isolation-window width in m/z units, used only when
        ``isolation_windows`` is ``None``.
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
        Lower and upper bounds with shape ``(batch_size * repeat_interleave,
        num_isotope_errors)``.
    """
    if precursors.dim() != 2 or precursors.size(1) < 3:
        raise ValueError("precursors must have shape (batch_size, >=3).")
    if repeat_interleave < 1:
        raise ValueError("repeat_interleave must be at least 1.")
    if isolation_window_width < 0:
        raise ValueError("isolation_window_width must be non-negative.")

    base_batch_size = precursors.size(0)
    charges = precursors[:, 1].to(device=device, dtype=dtype).repeat_interleave(repeat_interleave)
    if (charges <= 0).any().item():
        raise ValueError("precursor charges must be positive.")

    if isolation_windows is None:
        center_mzs = precursors[:, 2].to(device=device, dtype=dtype).repeat_interleave(repeat_interleave)
        half_width = float(isolation_window_width) / 2
        lower_offsets = torch.full_like(center_mzs, half_width)
        upper_offsets = torch.full_like(center_mzs, half_width)
    else:
        if isolation_windows.dim() != 2 or isolation_windows.shape != (base_batch_size, 3):
            raise ValueError(
                "isolation_windows must have shape (batch_size, 3) with [target_mz, lower_offset, upper_offset]."
            )
        windows = isolation_windows.to(device=device, dtype=dtype)
        if not torch.isfinite(windows).all().item():
            raise ValueError("isolation_windows must contain finite values.")
        if (windows[:, 1:] < 0).any().item():
            raise ValueError("isolation window offsets must be non-negative.")

        center_mzs = windows[:, 0].repeat_interleave(repeat_interleave)
        lower_offsets = windows[:, 1].repeat_interleave(repeat_interleave)
        upper_offsets = windows[:, 2].repeat_interleave(repeat_interleave)

    isotopes = torch.arange(
        isotope_error_range[0],
        isotope_error_range[1] + 1,
        device=device,
        dtype=dtype,
    )
    isotope_mass = torch.tensor(float(MASS_ISOTOPE), device=device, dtype=dtype)
    isotope_adjusted_centers = center_mzs[:, None] - isotopes[None, :] * isotope_mass / charges[:, None]

    lower_bounds = isotope_adjusted_centers - lower_offsets[:, None]
    upper_bounds = isotope_adjusted_centers + upper_offsets[:, None]
    return lower_bounds, upper_bounds
