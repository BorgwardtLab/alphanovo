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
    """Validate and normalize precursor matching mode names.

    The mode selects how a predicted peptide's mass is matched to the precursor,
    which drives the confidence penalty (a beam whose mass falls outside the matched
    bound is penalised by 1.0):

    - ``'window'`` uses the per-spectrum isolation window (commonly ~±0.7 Th), a
      looser bound that accepts more predictions. Requires a complete isolation
      window for every spectrum.
    - ``'ppm'`` uses a fixed ppm tolerance on the reported precursor m/z
      (e.g. ±50 ppm ≈ ±0.035 Th at m/z 700), a tighter bound; needs no windows.

    Recommendation: ``'window'`` yields **higher recall but lower precision** than
    ``'ppm'``, consistently across two independent evaluations:

    - Nine-species / MetaPTCM de novo benchmark, peptide ground truth from database
      search (some species via MaxQuant): mean mass_pep_recall 0.435 vs 0.422 and
      mass_pep_precision 0.453 vs 0.474; peptide accuracy essentially tied (~0.307).
    - HumanP1 HLA immunopeptidomics, orthogonal DIA-NN confirmation: ``'window'``
      keeps more high-confidence novel peptides and gets more DIA-confirmed in
      absolute terms, at a slightly lower per-candidate confirmation rate.

    Prefer ``'window'`` to maximise recall/discovery when complete isolation windows
    are available; prefer ``'ppm'`` when per-call precision matters more or windows
    are missing.

    Why ``'ppm'`` loses recall: it constrains decoding to the instrument-reported
    precursor m/z (within ``precursor_mass_tol``), which carries wrong-monoisotope
    picks (~1 Da / charge, i.e. ~0.5 Th at 2+) and pre-calibration drift. When the
    reported m/z is off, the true peptide falls outside the tight ppm bound and is
    rejected, whereas the wider isolation window (~±0.7 Th) still contains it, so
    ``'window'`` reaches peptides ``'ppm'`` cannot. (``isotope_error_range`` recovers
    some +1 mono-pick cases but not sub-Dalton drift.) This is a property of the
    decoding constraint, not of any particular reference: the recall gap holds
    uniformly across the benchmark's database-search ground truth (both the MaxQuant-
    and MSFragger-searched species), and we would expect it to shrink only against a
    reference that itself trusted the reported precursor.

    The database-search ground truth is nonetheless an accurate reference for this
    comparison because engines such as MaxQuant derive the precursor mass from the MS1
    isotope-pattern (envelope) feature and recalibrate it (``isotopeMatchTol`` /
    ``theorIsotopeCorrelation``, then ``firstSearchTol`` -> recalibration ->
    ``mainSearchTol`` in ``mqpar.xml``) rather than trusting the isolation window, so
    the reference peptide masses do not inherit the reported-precursor errors that
    ``'ppm'`` does.

    Parameters
    ----------
    mode : str
        Requested precursor matching mode.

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


def _per_spectrum_window_centers_offsets(
    isolation_windows: torch.Tensor,
    base_batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Per-spectrum window completeness (no missing/partial NaN rows) is validated at collate
    # time, so the scoring path trusts it here and only checks the structural shape contract.
    if isolation_windows.shape != (base_batch_size, 3):
        raise ValueError(
            "isolation_windows must have shape (batch_size, 3) with [target_mz, lower_offset, upper_offset]."
        )
    windows = isolation_windows.to(device=device, dtype=dtype)
    return windows[:, 0], windows[:, 1], windows[:, 2]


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
        In ``'window'`` mode, when no isolation windows are available. Per-spectrum
        window completeness is validated at collate time; no window is ever
        fabricated, so use ``precursor_match_mode='ppm'`` instead of supplying
        incomplete windows.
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
        center_mzs, lower_offsets, upper_offsets = _per_spectrum_window_centers_offsets(
            isolation_windows,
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
