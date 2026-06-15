"""Tests for isolation-window metadata helpers."""

import pytest

from alphanovo.utils.isolation_windows import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_completeness


def test_completeness_false_when_no_columns_present() -> None:
    assert validate_isolation_window_completeness({"charge", "precursor_mz"}) is False


def test_completeness_true_when_full_triple_present() -> None:
    assert validate_isolation_window_completeness({"charge", *ISOLATION_WINDOW_COLUMNS}) is True


def test_completeness_raises_on_partial_triple() -> None:
    partial = {ISOLATION_WINDOW_COLUMNS[0], ISOLATION_WINDOW_COLUMNS[1]}
    with pytest.raises(ValueError, match="Isolation-window metadata columns must be present together"):
        validate_isolation_window_completeness(partial)
