"""PTM decoder-capability and bootstrap-interval data contracts."""

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.ptm_holdout_panels import (
    _capability_series,
    _interval_bounds,
    decoder_capability,
)


class TestDecoderCapability:
    """Capability states come from decoder vocabularies, not from nonzero scores."""

    @pytest.mark.parametrize(
        ("model", "modification", "expected"),
        [
            ("alphanovo", "TMT6plex@K", "fixed"),
            ("rnova", "TMT6plex@K", "open"),
            ("casanovo", "Acetyl@Any_N-term", "fixed"),
            ("casanovo", "Phospho@S", "unsupported"),
            ("instanovoplus", "Phospho@S", "fixed"),
            ("instanovoplus", "GG@K", "unsupported"),
            ("instanovop", "Phospho@S", "fixed"),
            ("primenovoptm", "Phospho@S", "mass_only"),
            ("modanovo", "GG@K", "fixed"),
            ("modanovo", "TMT6plex@K", "unsupported"),
        ],
    )
    def test_pinned_decoder_support(self, model: str, modification: str, expected: str) -> None:
        assert decoder_capability(model, modification) == expected

    def test_unknown_model_fails_loudly(self) -> None:
        with pytest.raises(ValueError, match="no decoder capability contract"):
            decoder_capability("new_model", "Oxidation@M")


class TestCapabilityMissingValues:
    """Missing metric values remain unavailable across decoder-capability categories."""

    def test_missing_value_stays_nan_in_every_capability_series(self) -> None:
        values = np.array([np.nan, 0.5])
        series = _capability_series("casanovo", ["Phospho@S", "Oxidation@M"], values)
        plotted = [state_values for _, _, _, state_values in series]

        assert len(plotted) == 2
        assert all(np.isnan(state_values[0]) for state_values in plotted)


def test_percentile_bounds_are_not_clipped_to_the_point():

    intervals = pd.DataFrame(
        {
            "panel_key": ["alphanovo"],
            "stratum": ["rare"],
            "pep_recall": [0.1],
            "pep_recall_lo": [0.2],
            "pep_recall_hi": [0.4],
            "interval_status": ["estimable"],
        }
    )
    bounds = _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))
    np.testing.assert_allclose(bounds[:, 0], [0.2, 0.4])
    with pytest.raises(ValueError, match="stale bootstrap points"):
        _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.8]))


def test_non_estimable_bounds_are_unavailable_not_point_intervals():

    intervals = pd.DataFrame(
        {
            "panel_key": ["alphanovo"],
            "stratum": ["rare"],
            "pep_recall": [0.1],
            "pep_recall_lo": [np.nan],
            "pep_recall_hi": [np.nan],
            "interval_status": ["insufficient_units"],
        }
    )
    bounds = _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))
    assert np.isnan(bounds).all()
    intervals[["pep_recall_lo", "pep_recall_hi"]] = 0.1
    with pytest.raises(ValueError, match="non-estimable"):
        _interval_bounds(intervals, "alphanovo", "pep_recall", ["rare"], np.array([0.1]))
