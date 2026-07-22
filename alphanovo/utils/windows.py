"""Utilities for precursor isolation-window bounds, validation, and metadata I/O."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast, get_args

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from loguru import logger
from pyarrow import ipc

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing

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


def validate_isolation_window_values(target_mz: float, lower_offset: float, upper_offset: float) -> None:
    """Validate a single spectrum's isolation-window scalar values.

    Shared value contract for the scalar (per-spectrum) path, used by the mzML
    converter after parsing raw metadata fields to floats. The array and tensor
    validators enforce the same rules over vectorized inputs.

    Parameters
    ----------
    target_mz : float
        Isolation-window center m/z.
    lower_offset : float
        Lower offset from the center m/z.
    upper_offset : float
        Upper offset from the center m/z.

    Raises
    ------
    IsolationWindowInvalid
        If any value is non-finite, the target or lower edge is not positive,
        or either offset is negative.
    """
    for name, value in (
        ("isolation_window_target_mz", target_mz),
        ("isolation_window_lower_offset", lower_offset),
        ("isolation_window_upper_offset", upper_offset),
    ):
        if not math.isfinite(value):
            raise IsolationWindowInvalid(f"Invalid isolation-window value for {name}: {value!r}")
    if target_mz <= 0:
        raise IsolationWindowInvalid("Isolation-window target m/z must be positive.")
    if lower_offset < 0 or upper_offset < 0:
        raise IsolationWindowInvalid("Isolation-window offsets must be non-negative.")
    if target_mz - lower_offset <= 0:
        raise IsolationWindowInvalid("Isolation-window lower edge must be positive.")


def validate_isolation_window_completeness(present: set[str], *, where: str = "", strict: bool = False) -> bool:
    """Check that isolation-window metadata columns appear together.

    Upstream (converters and preprocessing) never aborts on window problems: an
    incomplete column set is warned about and treated as absent. Window presence
    and values are enforced only at the inference scoring chokepoint (``strict=True``
    here at collate/dataset-load time, and ``validate_isolation_window_tensor``).

    Parameters
    ----------
    present : set[str]
        Column names available in the source.
    where : str, optional
        Location description appended to the message.
    strict : bool, optional
        When ``True`` (inference scoring chokepoint), a partial column subset raises
        ``IsolationWindowMissing``. When ``False`` (default, converters and
        preprocessing), a partial subset is warned about and treated as absent.

    Returns
    -------
    bool
        ``True`` when all three isolation-window columns are present, ``False``
        when none are or when only a subset is present (a warning is logged).

    Raises
    ------
    IsolationWindowMissing
        If ``strict`` and only a non-empty subset of the columns is present.
    """
    expected = set(ISOLATION_WINDOW_COLUMNS)
    available = present & expected
    if not available:
        return False
    if available != expected:
        location = _location_suffix(where)
        if strict:
            raise IsolationWindowMissing(
                f"Isolation-window metadata columns must be present together{location}: "
                f"{list(ISOLATION_WINDOW_COLUMNS)}"
            )
        logger.warning(
            f"Incomplete isolation-window metadata columns{location}: found {sorted(available)}, "
            f"expected {list(ISOLATION_WINDOW_COLUMNS)}. Treating as absent."
        )
        return False
    return True


def validate_isolation_window_metadata(metadata: Any, *, where: str = "") -> bool:
    """Sanitize isolation-window metadata, warning on unusable rows.

    Upstream policy: never abort on a missing or invalid window. Complete
    isolation-window columns are coerced to ``float64`` in place (non-numeric
    entries become ``NaN``); rows that are missing (``NaN``), infinite, or have a
    negative offset are warned about but left as-is. Presence and values are
    enforced only at the inference scoring chokepoint
    (``validate_isolation_window_tensor`` at collate time), so ppm-mode inference
    is unaffected and window-mode inference still fails loudly.

    Parameters
    ----------
    metadata : Any
        Mapping-like object or DataFrame-like object containing precursor
        metadata columns. Complete isolation-window columns are coerced to
        ``float64`` in place when the object supports item assignment.
    where : str, optional
        Location description appended to the warning message.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent (or only a subset is present).
    """
    present = set(metadata) if isinstance(metadata, Mapping) else set(metadata.columns)
    if not validate_isolation_window_completeness(present, where=where):
        return False

    location = _location_suffix(where)
    arrays = [
        pd.to_numeric(pd.Series(np.asarray(metadata[col]).ravel()), errors="coerce").to_numpy(dtype=np.float64)
        for col in ISOLATION_WINDOW_COLUMNS
    ]
    values = np.column_stack(arrays)
    unusable = (
        np.isnan(values).any(axis=1)
        | np.isinf(values).any(axis=1)
        | (values[:, 0] <= 0)
        | (values[:, 1:] < 0).any(axis=1)
        | (values[:, 0] - values[:, 1] <= 0)
    )
    if unusable.any():
        logger.warning(
            f"{int(unusable.sum())}/{len(values)} spectra have a missing or invalid isolation window{location}; "
            "left as-is and enforced at inference in window mode."
        )

    for idx, col in enumerate(ISOLATION_WINDOW_COLUMNS):
        metadata[col] = values[:, idx]
    return True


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
        raise IsolationWindowMissing("isolation_windows must not contain NaN values.")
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


def validate_hdf_precursor_group_isolation_windows(precursor_group: Any, *, where: str) -> bool:
    """Validate isolation-window metadata under an HDF precursor group.

    Parameters
    ----------
    precursor_group : Any
        HDF group containing precursor columns.
    where : str
        Location used in error messages.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    present = set(precursor_group.keys())
    iso_present = present & set(ISOLATION_WINDOW_COLUMNS)
    if not iso_present:
        return False
    metadata = {col: precursor_group[col][:] for col in iso_present}
    return validate_isolation_window_metadata(metadata, where=where)


def validate_hdf_file_isolation_windows(hdf_path: Path) -> bool:
    """Validate isolation-window metadata in a flat spectral-library HDF file.

    Parameters
    ----------
    hdf_path : Path
        HDF file containing ``library/precursor_df``.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    with h5py.File(hdf_path, "r") as handle:
        return validate_hdf_precursor_group_isolation_windows(
            handle["library"]["precursor_df"],
            where=str(hdf_path),
        )


def validate_arrow_table_isolation_windows(table: pa.Table | pa.RecordBatch, *, where: str) -> bool:
    """Validate isolation-window metadata in an Arrow table or record batch.

    Parameters
    ----------
    table : pyarrow.Table | pyarrow.RecordBatch
        Arrow data containing precursor rows.
    where : str
        Location used in error messages.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    if not validate_isolation_window_completeness(set(table.schema.names), where=where):
        return False
    metadata = {col: table.column(table.schema.get_field_index(col)).to_pylist() for col in ISOLATION_WINDOW_COLUMNS}
    return validate_isolation_window_metadata(metadata, where=where)


def validate_arrow_split_isolation_windows(split_dir: Path) -> None:
    """Validate isolation-window metadata across all shards in an Arrow split.

    Parameters
    ----------
    split_dir : Path
        Directory containing ``data-*.arrow`` IPC stream shards.
    """
    for shard_path in sorted(split_dir.glob("data-*.arrow")):
        with shard_path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            if not validate_isolation_window_completeness(set(reader.schema.names), where=str(shard_path)):
                continue
            for batch in reader:
                validate_arrow_table_isolation_windows(batch, where=str(shard_path))
