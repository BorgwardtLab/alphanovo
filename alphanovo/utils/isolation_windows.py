"""Utilities for precursor isolation-window bounds."""

from collections.abc import Mapping
from typing import Any, Literal, cast, get_args

import numpy as np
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
    """Validate a precursor matching mode.

    Parameters
    ----------
    mode : str
        Requested precursor matching mode, either ``'ppm'`` or ``'window'``.

    Returns
    -------
    PrecursorMatchMode
        The validated mode, one of ``'ppm'`` or ``'window'``.

    Raises
    ------
    ValueError
        If ``mode`` is not a recognised precursor matching mode.
    """
    valid_modes = get_args(PrecursorMatchMode)
    if mode not in valid_modes:
        raise ValueError(f"precursor_match_mode must be one of {valid_modes}, got {mode!r}.")
    return cast("PrecursorMatchMode", mode)


def _location_suffix(where: str) -> str:
    """Return a human-readable location suffix for error messages."""
    return f" in {where}" if where else ""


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
        location = _location_suffix(where)
        raise IsolationWindowMetadataError(
            f"Isolation-window metadata columns must be present together{location}: {list(ISOLATION_WINDOW_COLUMNS)}"
        )
    return True


def validate_isolation_window_metadata(metadata: Any, *, where: str = "") -> bool:
    """Validate complete-or-absent isolation-window metadata.

    Parameters
    ----------
    metadata : Any
        Mapping-like object or DataFrame-like object containing precursor
        metadata columns. Complete isolation-window columns are coerced to
        ``float64`` in place when the object supports item assignment.
    where : str, optional
        Location description appended to error messages.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.

    Raises
    ------
    IsolationWindowMetadataError
        If only a subset of isolation-window columns is present, any value is
        missing, non-numeric, infinite, or any offset is negative.
    """
    present = set(metadata) if isinstance(metadata, Mapping) else set(metadata.columns)
    if not validate_isolation_window_completeness(present, where=where):
        return False

    arrays: list[np.ndarray] = []
    location = _location_suffix(where)
    for col in ISOLATION_WINDOW_COLUMNS:
        try:
            arrays.append(np.asarray(metadata[col], dtype=np.float64))
        except (TypeError, ValueError) as error:
            raise IsolationWindowMetadataError(
                f"Invalid isolation-window value in column {col!r}{location}."
            ) from error

    values = np.column_stack(arrays)
    missing_rows = np.isnan(values).any(axis=1)
    if missing_rows.any():
        raise IsolationWindowMetadataError(
            f"{int(missing_rows.sum())}/{len(values)} spectra have a missing or partial isolation window{location}. "
            "Isolation-window columns must be complete for every spectrum; regenerate the source with complete "
            "windows or drop the isolation-window columns before conversion."
        )
    if np.isinf(values).any():
        raise IsolationWindowMetadataError(f"Isolation-window values must not be infinite{location}.")
    if (values[:, 1:] < 0).any():
        raise IsolationWindowMetadataError(f"Isolation-window offsets must be non-negative{location}.")

    for idx, col in enumerate(ISOLATION_WINDOW_COLUMNS):
        metadata[col] = values[:, idx]
    return True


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
    NoIsolationWindowError
        In ``'window'`` mode, when no isolation windows are available.
    """
    if precursors.dim() != 2 or precursors.size(1) < 3:
        raise ValueError("precursors must have shape (batch_size, >=3).")
    if repeat_interleave < 1:
        raise ValueError("repeat_interleave must be at least 1.")
    if precursor_mass_tol < 0:
        raise ValueError("precursor_mass_tol must be non-negative.")

    base_batch_size = precursors.size(0)

    charges = precursors[:, 1].to(device=device, dtype=dtype)
    precursor_mzs = precursors[:, 2].to(device=device, dtype=dtype)

    if precursor_match_mode == "ppm":
        tolerance_mz = precursor_mzs * float(precursor_mass_tol) * 1e-6
        center_mzs, lower_offsets, upper_offsets = precursor_mzs, tolerance_mz, tolerance_mz
    elif precursor_match_mode == "window":
        if isolation_windows is None:
            raise NoIsolationWindowError(
                "precursor_match_mode='window' but no isolation windows are available. "
                "Provide per-spectrum isolation windows or use precursor_match_mode='ppm'."
            )
        # Per-spectrum window completeness (no missing/partial NaN rows) is validated at collate
        # time, so the scoring path trusts it here and only checks the structural shape contract.
        if isolation_windows.shape != (base_batch_size, 3):
            raise ValueError(
                "isolation_windows must have shape (batch_size, 3) with [target_mz, lower_offset, upper_offset]."
            )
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
