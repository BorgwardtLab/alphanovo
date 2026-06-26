"""Tests for isolation-window metadata helpers."""

import pytest
import torch

from alphanovo.errors import IsolationWindowMetadataError, NoIsolationWindowError
from alphanovo.utils.isolation_windows import (
    ISOLATION_WINDOW_COLUMNS,
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_completeness,
)


def _bounds(isolation_windows: torch.Tensor | None, isolation_window_width: float | None):
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])  # [neutral_mass, charge, precursor_mz]
    return compute_isotope_adjusted_precursor_bounds(
        precursors=precursors,
        isolation_windows=isolation_windows,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        precursor_match_mode="window",
        isolation_window_width=isolation_window_width,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_window_bounds_raise_without_window_or_fallback() -> None:
    with pytest.raises(NoIsolationWindowError):
        _bounds(isolation_windows=None, isolation_window_width=None)


def test_window_bounds_raise_on_missing_per_spectrum_window() -> None:
    windows = torch.tensor([[float("nan"), float("nan"), float("nan")]])
    with pytest.raises(NoIsolationWindowError):
        _bounds(isolation_windows=windows, isolation_window_width=None)


def test_window_bounds_fill_missing_window_with_fallback_width() -> None:
    windows = torch.tensor([[float("nan"), float("nan"), float("nan")]])
    lower, upper = _bounds(isolation_windows=windows, isolation_window_width=2.0)
    assert torch.isfinite(lower).all()
    assert torch.isfinite(upper).all()


def test_completeness_false_when_no_columns_present() -> None:
    assert validate_isolation_window_completeness({"charge", "precursor_mz"}) is False


def test_completeness_true_when_full_triple_present() -> None:
    assert validate_isolation_window_completeness({"charge", *ISOLATION_WINDOW_COLUMNS}) is True


def test_completeness_raises_on_partial_triple() -> None:
    partial = {ISOLATION_WINDOW_COLUMNS[0], ISOLATION_WINDOW_COLUMNS[1]}
    with pytest.raises(
        IsolationWindowMetadataError, match="Isolation-window metadata columns must be present together"
    ):
        validate_isolation_window_completeness(partial)
