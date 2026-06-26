"""Utilities for precursor isolation-window bounds."""

from typing import Literal, cast, get_args

import torch
from alphabase.constants.atom import MASS_ISOTOPE

from alphanovo.errors import IsolationWindowMetadataError, NoIsolationWindowError

ISOLATION_WINDOW_COLUMNS: tuple[str, str, str] = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
PrecursorMatchMode = Literal["ppm", "window"]


def validate_precursor_match_mode(mode: str) -> PrecursorMatchMode:
    """Validate and normalize precursor matching mode names."""
    valid_modes = get_args(PrecursorMatchMode)
    if mode not in valid_modes:
        raise ValueError(f"precursor_match_mode must be one of {valid_modes}, got {mode!r}.")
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
    IsolationWindowMetadataError
        If only a strict, non-empty subset of the columns is present.
    """
    expected = set(ISOLATION_WINDOW_COLUMNS)
    available = present & expected
    if not available:
        return False
    if available != expected:
        location = f" in {where}" if where else ""
        raise IsolationWindowMetadataError(
            f"Isolation-window metadata columns must be present together{location}: {list(ISOLATION_WINDOW_COLUMNS)}"
        )
    return True


def _per_spectrum_window_centers_offsets(  # noqa: PLR0913
    isolation_windows: torch.Tensor,
    precursor_mzs: torch.Tensor,
    half_width: float | None,
    base_batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isolation_windows.shape != (base_batch_size, 3):
        raise ValueError(
            "isolation_windows must have shape (batch_size, 3) with [target_mz, lower_offset, upper_offset]."
        )
    windows = isolation_windows.to(device=device, dtype=dtype)
    if half_width is None:
        # Strict: every spectrum must carry a per-spectrum window when no fallback width
        # is configured. A missing (NaN) window fails loudly rather than being skipped.
        missing = torch.isnan(windows).any(dim=1)
        if missing.any():
            raise NoIsolationWindowError(
                f"{int(missing.sum())} of {base_batch_size} spectra have no isolation window and no "
                "isolation_window_width fallback is configured. Provide isolation windows, set "
                "inference.isolation_window_width, or use precursor_match_mode='ppm'."
            )
        return windows[:, 0], windows[:, 1], windows[:, 2]
    # Opt-in fixed-width fallback for spectra whose per-spectrum window is missing.
    missing_rows = torch.isnan(windows).all(dim=1)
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
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    precursor_match_mode: str,
    *,
    isolation_window_width: float | None = None,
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
        isolation window.
    isolation_window_width : float | None, optional
        Optional, user-specified full window width (m/z) used as a fallback for
        spectra whose per-spectrum window is missing. ``None`` (the default) means
        no fallback: any spectrum lacking a per-spectrum window raises
        ``NoIsolationWindowError`` rather than being skipped.

    Raises
    ------
    NoIsolationWindowError
        In ``'window'`` mode, when a spectrum has no per-spectrum window and no
        ``isolation_window_width`` fallback is configured.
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
    if precursor_mass_tol < 0:
        raise ValueError("precursor_mass_tol must be non-negative.")
    if isolation_window_width is not None and isolation_window_width < 0:
        raise ValueError("isolation_window_width must be non-negative.")

    base_batch_size = precursors.size(0)
    charges = precursors[:, 1].to(device=device, dtype=dtype)
    if (charges <= 0).any().item():
        raise ValueError("precursor charges must be positive.")

    precursor_mzs = precursors[:, 2].to(device=device, dtype=dtype)
    half_width = None if isolation_window_width is None else float(isolation_window_width) / 2

    if precursor_match_mode == "ppm":
        # Symmetric ppm tolerance centred on the precursor m/z, matching Casanovo's
        # ``_calc_mass_error`` convention (tolerance relative to the observed precursor m/z).
        tolerance_mz = precursor_mzs * float(precursor_mass_tol) * 1e-6
        center_mzs, lower_offsets, upper_offsets = precursor_mzs, tolerance_mz, tolerance_mz
    elif precursor_match_mode == "window":
        if isolation_windows is None and half_width is None:
            # Strict: window mode needs a window source. With neither per-spectrum windows
            # nor a user-specified fallback width, fail loudly instead of silently skipping
            # the precursor constraint. Never fabricate a window.
            raise NoIsolationWindowError(
                "precursor_match_mode='window' but no isolation windows are available and no "
                "isolation_window_width fallback is configured. Provide isolation windows, set "
                "inference.isolation_window_width, or use precursor_match_mode='ppm'."
            )
        if isolation_windows is None:
            # User-specified fallback width centred on the precursor m/z.
            fixed_offsets = torch.full_like(precursor_mzs, half_width)
            center_mzs, lower_offsets, upper_offsets = precursor_mzs, fixed_offsets, fixed_offsets
        else:
            center_mzs, lower_offsets, upper_offsets = _per_spectrum_window_centers_offsets(
                isolation_windows,
                precursor_mzs,
                half_width,
                base_batch_size,
                device=device,
                dtype=dtype,
            )
    else:
        raise ValueError(f"precursor_match_mode must be one of ('ppm', 'window'), got {precursor_match_mode!r}.")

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
