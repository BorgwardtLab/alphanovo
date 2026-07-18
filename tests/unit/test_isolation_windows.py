"""Tests for isolation-window metadata helpers."""

import pytest
import torch

from alphanovo.errors import IsolationWindowMetadataError, NoIsolationWindowError
from alphanovo.utils.isolation_windows import (
    ISOLATION_WINDOW_COLUMNS,
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_completeness,
    validate_isolation_window_metadata,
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
    with pytest.raises(NoIsolationWindowError):
        _bounds(isolation_windows=None)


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


def test_metadata_rejects_nan_rows() -> None:
    metadata = {
        "isolation_window_target_mz": [500.1, 600.2],
        "isolation_window_lower_offset": [0.4, float("nan")],
        "isolation_window_upper_offset": [0.6, 0.7],
    }

    with pytest.raises(IsolationWindowMetadataError, match="missing or partial isolation window"):
        validate_isolation_window_metadata(metadata, where="test metadata")


def test_metadata_coerces_complete_columns_to_float() -> None:
    metadata = {
        "isolation_window_target_mz": ["500.1"],
        "isolation_window_lower_offset": ["0.4"],
        "isolation_window_upper_offset": ["0.6"],
    }

    assert validate_isolation_window_metadata(metadata) is True
    assert metadata["isolation_window_target_mz"].tolist() == [500.1]
