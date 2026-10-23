"""Generic bootstrap arithmetic for continuous observations and paired means."""

import numpy as np
import pytest

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap, multinomial_weights, percentile_interval


@pytest.mark.parametrize("reference", [None, 0])
def test_large_integer_observations_do_not_overflow(reference):
    values = np.asarray([[-(2**62), 2**62]] * 3, dtype=np.int64)
    result = cluster_bootstrap(
        values, np.asarray(["first", "first", "second"]), reference=reference, settings=BootstrapSettings(replicates=40)
    )
    expected = np.asarray([-(2**62), 2**62], dtype=np.float64)
    if reference is not None:
        expected = expected - expected[reference]

    np.testing.assert_array_equal(result.estimates, expected)
    np.testing.assert_array_equal(result.replicates, np.broadcast_to(expected, (40, 2)))


def test_continuous_observations_use_weighted_shared_cluster_draws():
    values = np.asarray([[1.25, -4.5, 8], [3, -1, 1], [7.5, 2, -5], [-0.75, 3, 2], [2, 9, 4.5], [8.5, 6, -3.25]])
    clusters = np.asarray(["alpha", "beta", "beta", "gamma", "gamma", "gamma"])
    settings = BootstrapSettings(replicates=123, seed=13, chunk_size=7)
    absolute = cluster_bootstrap(values, clusters, settings=settings, scale=2.5)
    paired = cluster_bootstrap(values, clusters, reference=1, settings=settings, scale=2.5)
    counts = np.asarray([1, 2, 3])
    totals = np.asarray([[1.25, -4.5, 8], [10.5, 1, -4], [9.75, 18, 3.25]])
    weights = np.random.default_rng(13).multinomial(3, np.full(3, 1 / 3), size=123)
    expected_draws = (weights @ totals) / (weights @ counts)[:, None] * 2.5

    np.testing.assert_array_equal(absolute.replicates, expected_draws)
    np.testing.assert_allclose(absolute.estimates, np.mean(values, axis=0) * 2.5, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        paired.replicates, absolute.replicates - absolute.replicates[:, 1, None], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(paired.estimates, absolute.estimates - absolute.estimates[1], rtol=0, atol=1e-14)
    assert paired.statuses[1] == "reference"
    assert absolute.n_units == paired.n_units == 3


@pytest.mark.parametrize(("confidence_level", "expected"), [(0.5, (25, 75)), (0.8, (10, 90)), (0.95, (2.5, 97.5))])
def test_confidence_level_selects_central_percentile_endpoints(confidence_level, expected):
    lower, upper, status = percentile_interval(np.arange(101), 101, confidence_level=confidence_level)

    assert (lower, upper) == expected
    assert status == "estimable"


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_cluster_bootstrap_rejects_nonfinite_observations(invalid_value):
    values = np.asarray([[1.0], [invalid_value]])

    with pytest.raises(ValueError, match="finite"):
        cluster_bootstrap(values, np.asarray(["first", "second"]), settings=BootstrapSettings(replicates=2))


@pytest.mark.parametrize("confidence_level", [0, 1, np.nan])
def test_percentile_interval_rejects_invalid_confidence_levels(confidence_level):
    with pytest.raises(ValueError, match="Confidence level"):
        percentile_interval(np.arange(5), 5, confidence_level=confidence_level)


@pytest.mark.parametrize("chunk_size", [1, 7, 100])
def test_multiplicity_chunks_preserve_draw_order_and_caller_rng_state(chunk_size):
    rng = np.random.default_rng(19)
    expected_rng = np.random.default_rng(19)
    rng.random(5)
    expected_rng.random(5)

    chunks = list(multinomial_weights(4, 53, rng, chunk_size=chunk_size))
    expected = expected_rng.multinomial(4, np.full(4, 0.25), size=53)

    np.testing.assert_array_equal(np.concatenate(chunks), expected)
    assert all(len(chunk) <= chunk_size for chunk in chunks)
    np.testing.assert_array_equal(rng.integers(1000, size=8), expected_rng.integers(1000, size=8))


def test_shared_multiplicities_support_paired_ratios_and_subset_denominators():
    sizes = np.array([1, 3, 2])
    hits = np.array([[1, 0], [1, 2], [0, 1]])
    emissions = np.array([[1, 0], [1, 3], [0, 2]])
    weights = np.concatenate(list(multinomial_weights(3, 113, np.random.default_rng(42), chunk_size=7)))
    oracle = np.random.default_rng(42).multinomial(3, np.full(3, 1 / 3), size=113)

    recall = (weights @ hits) / (weights @ sizes)[:, None]
    precision_denominators = weights @ emissions
    precision = np.divide(
        weights @ hits,
        precision_denominators,
        out=np.full((113, 2), np.nan),
        where=precision_denominators > 0,
    )
    np.testing.assert_array_equal(recall, (oracle @ hits) / (oracle @ sizes)[:, None])
    np.testing.assert_allclose(
        recall[:, 1] - recall[:, 0], (weights @ (hits[:, 1] - hits[:, 0])) / (weights @ sizes), rtol=0, atol=1e-15
    )
    assert np.isnan(precision).any()
    assert np.isfinite(recall).all()

    subset = np.array([0, 2])
    subset_sizes = weights[:, subset] @ sizes[subset]
    assert np.any(subset_sizes == 0)
    np.testing.assert_array_equal(subset_sizes, oracle[:, subset] @ sizes[subset])


@pytest.mark.parametrize(
    ("samples", "units_count", "reference", "expected"),
    [
        ([0.5, 0.75], 1, False, "insufficient_units"),
        ([0.5, np.nan], 2, False, "incomplete_support"),
        ([1.0, 1.0], 2, False, "degenerate"),
        ([0.0, 0.0], 2, True, "reference"),
    ],
)
def test_unavailable_interval_and_structural_reference_statuses(samples, units_count, reference, expected):
    lower, upper, status = percentile_interval(np.asarray(samples), units_count, reference=reference)

    assert status == expected
    if reference:
        assert lower == upper == 0
    else:
        assert np.isnan(lower)
        assert np.isnan(upper)


@pytest.mark.parametrize(
    ("units_count", "replicates_count", "chunk_size"),
    [(0, 2, 1), (1, 1, 1), (1, 2, 0), (True, 2, 1), (1, 2.5, 1)],
)
def test_multiplicity_iterator_rejects_invalid_sizes(units_count, replicates_count, chunk_size):
    with pytest.raises(ValueError, match="integer"):
        list(multinomial_weights(units_count, replicates_count, np.random.default_rng(42), chunk_size=chunk_size))
