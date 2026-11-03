"""Generic bootstrap arithmetic for continuous observations and shared draws."""

import numpy as np
import pytest

from alphanovo.utils.bootstrap import (
    BATCH_SIZE,
    BootstrapSettings,
    cluster_bootstrap,
    multinomial_weights,
    percentile_interval,
)


def test_continuous_observations_use_weighted_shared_cluster_draws(monkeypatch):
    weights = np.asarray([[2, 0], [1, 1], [0, 2]])
    monkeypatch.setattr("alphanovo.utils.bootstrap.multinomial_weights", lambda *args, **kwargs: iter([weights]))
    values = np.asarray([[0, 1], [1, 0.5], [0.5, 0]])
    clusters = np.asarray(["alpha", "beta", "beta"])

    result = cluster_bootstrap(
        values, clusters, settings=BootstrapSettings(replicates=3, confidence_level=0.5), scale=4
    )

    np.testing.assert_array_equal(result.estimates, [2, 2])
    np.testing.assert_array_equal(result.replicates, [[0, 4], [2, 2], [3, 1]])
    np.testing.assert_array_equal(result.lower, [1, 1.5])
    np.testing.assert_array_equal(result.upper, [2.5, 3])
    assert result.statuses == ("estimable", "estimable")
    assert result.n_units == 2


@pytest.mark.parametrize(("confidence_level", "expected"), [(0.5, (25, 75)), (0.8, (10, 90)), (0.95, (2.5, 97.5))])
def test_confidence_level_selects_central_percentile_endpoints(confidence_level, expected):
    lower, upper, status = percentile_interval(np.arange(101), 101, confidence_level=confidence_level)

    assert (lower, upper) == pytest.approx(expected)
    assert status == "estimable"


def test_cluster_bootstrap_rejects_nonfinite_observations():
    with pytest.raises(ValueError, match="finite"):
        cluster_bootstrap(np.asarray([[1.0], [np.nan]]), np.asarray(["first", "second"]))


@pytest.mark.parametrize("confidence_level", [0, 1, np.nan])
def test_percentile_interval_rejects_invalid_confidence_levels(confidence_level):
    with pytest.raises(ValueError, match="Confidence level"):
        percentile_interval(np.arange(5), 5, confidence_level=confidence_level)


def test_batched_multiplicities_equal_one_unbatched_draw():
    replicates = 2 * BATCH_SIZE + 3
    rng = np.random.default_rng(19)
    unbatched_rng = np.random.default_rng(19)

    batches = list(multinomial_weights(4, replicates, rng))
    expected = unbatched_rng.multinomial(4, np.full(4, 0.25), size=replicates)

    np.testing.assert_array_equal(np.concatenate(batches), expected)
    assert all(len(batch) <= BATCH_SIZE for batch in batches)
    assert rng.bit_generator.state == unbatched_rng.bit_generator.state


@pytest.mark.parametrize(
    ("samples", "units_count", "expected"),
    [
        ([0.5, 0.75], 1, "insufficient_units"),
        ([0.5, np.nan], 2, "incomplete_support"),
        ([1.0, 1.0], 2, "degenerate"),
    ],
)
def test_unavailable_interval_statuses(samples, units_count, expected):
    lower, upper, status = percentile_interval(np.asarray(samples), units_count)

    assert status == expected
    assert np.isnan(lower)
    assert np.isnan(upper)


@pytest.mark.parametrize(("units_count", "replicates_count"), [(0, 2), (1, 1)])
def test_multiplicity_iterator_rejects_invalid_sizes(units_count, replicates_count):
    with pytest.raises(ValueError, match="positive"):
        list(multinomial_weights(units_count, replicates_count, np.random.default_rng(42)))
