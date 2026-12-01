"""Generic bootstrap arithmetic for continuous observations and shared draws."""

import numpy as np
import pytest

from alphanovo.utils.bootstrap import (
    BATCH_SIZE,
    BootstrapSettings,
    cluster_bootstrap,
    multinomial_weights,
    paired_cluster_sums,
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
    np.testing.assert_array_equal(result.draws, [[0, 4], [2, 2], [3, 1]])
    np.testing.assert_array_equal(result.lower, [1, 1.5])
    np.testing.assert_array_equal(result.upper, [2.5, 3])
    assert result.statuses == ("estimable", "estimable")
    assert result.n_units == 2


def test_paired_sums_share_cluster_weights_between_overlapping_groups():
    large_count = 2**53 + 1
    groups = {
        "one": (np.array([2, 0, 0]), np.array([[1], [70], [90]], dtype=np.int8)),
        "two": (np.array([1, 2]), np.array([[0.0, 1.0], [1.0, 0.0]])),
        "rare": (np.array([127], dtype=np.int8), np.array([[large_count]], dtype=np.uint64)),
    }
    replicates = BATCH_SIZE + 1
    draws = paired_cluster_sums(groups, 128, replicates, np.random.default_rng(42))
    weights = np.random.default_rng(42).multinomial(128, np.full(128, 1 / 128), size=replicates)

    np.testing.assert_array_equal(draws["one"][:, 0], 160 * weights[:, 0] + weights[:, 2], strict=True)
    np.testing.assert_array_equal(draws["two"], weights[:, [2, 1]].astype(float), strict=True)
    np.testing.assert_array_equal(draws["rare"][:, 0], weights[:, 127].astype(np.uint64) * large_count, strict=True)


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
    ("samples", "n_units", "expected"),
    [
        ([0.5, 0.75], 1, "insufficient_units"),
        ([0.5, np.nan], 2, "incomplete_support"),
        ([1.0, 1.0], 2, "degenerate"),
    ],
)
def test_unavailable_interval_statuses(samples, n_units, expected):
    lower, upper, status = percentile_interval(np.asarray(samples), n_units)

    assert status == expected
    assert np.isnan(lower)
    assert np.isnan(upper)


@pytest.mark.parametrize(("n_units", "n_replicates"), [(0, 2), (1, 1)])
def test_multiplicity_iterator_rejects_invalid_sizes(n_units, n_replicates):
    with pytest.raises(ValueError, match="positive"):
        list(multinomial_weights(n_units, n_replicates, np.random.default_rng(42)))
