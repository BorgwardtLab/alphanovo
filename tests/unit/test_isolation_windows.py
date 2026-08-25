"""Tests for isolation-window metadata helpers."""

import numpy as np
import pytest
import torch

from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing
from alphanovo.utils.window_metadata import (
    ISOLATION_WINDOW_COLUMNS,
    validate_isolation_window_completeness,
    validate_isolation_window_metadata,
)
from alphanovo.utils.window_scoring import (
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_tensor,
)


def _bounds(isolation_windows: torch.Tensor | None):
    precursors = torch.tensor([[1000.0, 2.0, 501.0]])  # [neutral_mass, charge, precursor_mz]
    return compute_isotope_adjusted_precursor_bounds(
        precursors=precursors,
        isolation_windows=isolation_windows,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        precursor_match_mode="window",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_window_bounds_raise_without_windows() -> None:
    with pytest.raises(IsolationWindowMissing):
        _bounds(isolation_windows=None)


@pytest.mark.parametrize(
    ("windows", "error", "match"),
    [
        (torch.tensor([[501.0, float("nan"), 0.6]]), IsolationWindowMissing, "must not contain NaN"),
        (torch.tensor([[501.0, float("inf"), 0.6]]), IsolationWindowInvalid, "must not contain infinite"),
        (torch.tensor([[0.0, 0.4, 0.6]]), IsolationWindowInvalid, "target m/z must be positive"),
        (torch.tensor([[0.3, 0.4, 0.6]]), IsolationWindowInvalid, "lower edge must be positive"),
        (torch.tensor([[501.0, -0.4, 0.6]]), IsolationWindowInvalid, "offsets must be non-negative"),
        (torch.tensor([501.0, 0.4, 0.6]), IsolationWindowInvalid, "shape"),
    ],
)
def test_window_bounds_reject_invalid_windows(windows: torch.Tensor, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        _bounds(isolation_windows=windows)


@pytest.mark.parametrize(
    ("precursor_mass_tol", "isotope_error_range", "match"),
    [
        (float("nan"), (0, 1), "precursor_mass_tol must be finite and non-negative"),
        (50.0, (1, 0), "isotope_error_range"),
    ],
)
def test_bounds_reject_invalid_configuration(
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        compute_isotope_adjusted_precursor_bounds(
            precursors=torch.tensor([[1000.0, 2.0, 501.0]]),
            isolation_windows=None,
            precursor_mass_tol=precursor_mass_tol,
            isotope_error_range=isotope_error_range,
            precursor_match_mode="ppm",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


def test_validate_tensor_rejects_row_count_mismatch() -> None:
    windows = torch.tensor([[501.0, 0.4, 0.6], [502.0, 0.4, 0.6]])
    with pytest.raises(IsolationWindowInvalid, match="must have 1 rows"):
        validate_isolation_window_tensor(windows, expected_rows=1)


def test_validate_tensor_accepts_complete_windows() -> None:
    windows = torch.tensor([[501.0, 0.4, 0.6]])
    validate_isolation_window_tensor(windows, expected_rows=1)


def test_completeness_false_when_no_columns_present() -> None:
    assert validate_isolation_window_completeness({"charge", "precursor_mz"}) is False


def test_completeness_true_when_full_triple_present() -> None:
    assert validate_isolation_window_completeness({"charge", *ISOLATION_WINDOW_COLUMNS}) is True


def test_completeness_warns_on_partial_triple(caplog) -> None:
    partial = {ISOLATION_WINDOW_COLUMNS[0], ISOLATION_WINDOW_COLUMNS[1]}
    assert validate_isolation_window_completeness(partial, where="test") is False
    assert "Incomplete isolation-window metadata columns" in caplog.text


def test_metadata_warns_on_nan_rows_and_preserves_them(caplog) -> None:
    metadata = {
        "isolation_window_target_mz": [500.1, 600.2],
        "isolation_window_lower_offset": [0.4, float("nan")],
        "isolation_window_upper_offset": [0.6, 0.7],
    }

    assert validate_isolation_window_metadata(metadata, where="test metadata") is True
    assert np.isnan(metadata["isolation_window_lower_offset"][1])
    assert "missing or invalid isolation window" in caplog.text


def test_metadata_coerces_complete_columns_to_float() -> None:
    metadata = {
        "isolation_window_target_mz": ["500.1"],
        "isolation_window_lower_offset": ["0.4"],
        "isolation_window_upper_offset": ["0.6"],
    }

    assert validate_isolation_window_metadata(metadata) is True
    assert metadata["isolation_window_target_mz"].tolist() == [500.1]
