"""Generic bootstrap arithmetic for continuous observations and paired means."""

import numpy as np
import pytest

from alphanovo.utils.bootstrap import BootstrapSettings, cluster_bootstrap, multinomial_weights, percentile_interval


@pytest.fixture
def cluster_sample(monkeypatch):
    weights = np.asarray([[2, 0], [1, 1], [0, 2]])
    monkeypatch.setattr("alphanovo.utils.bootstrap.multinomial_weights", lambda *args, **kwargs: iter([weights]))
    values = np.asarray([[0, 1], [1, 0.5], [0.5, 0]])
    clusters = np.asarray(["alpha", "beta", "beta"])
    return values, clusters, BootstrapSettings(replicates=3, confidence_level=0.5)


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


def test_continuous_observations_use_weighted_shared_cluster_draws(cluster_sample):
    values, clusters, settings = cluster_sample
    absolute = cluster_bootstrap(values, clusters, settings=settings, scale=4)
    paired = cluster_bootstrap(values, clusters, reference=1, settings=settings, scale=4)

    np.testing.assert_array_equal(absolute.estimates, [2, 2])
    np.testing.assert_array_equal(absolute.replicates, [[0, 4], [2, 2], [3, 1]])
    np.testing.assert_array_equal(absolute.lower, [1, 1.5])
    np.testing.assert_array_equal(absolute.upper, [2.5, 3])
    np.testing.assert_array_equal(paired.estimates, [0, 0])
    np.testing.assert_array_equal(paired.replicates, [[-4, 0], [0, 0], [2, 0]])
    np.testing.assert_array_equal(paired.lower, [-2, 0])
    np.testing.assert_array_equal(paired.upper, [1, 0])
    assert paired.statuses == ("estimable", "reference")
    assert absolute.n_units == paired.n_units == 2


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
    unchunked_rng = np.random.default_rng(19)
    rng.random(5)
    unchunked_rng.random(5)
    initial_state = rng.bit_generator.state

    chunks = list(multinomial_weights(4, 53, rng, chunk_size=chunk_size))
    unchunked = list(multinomial_weights(4, 53, unchunked_rng, chunk_size=53))
    weights = np.concatenate(chunks)

    np.testing.assert_array_equal(weights, np.concatenate(unchunked))
    assert weights.shape == (53, 4)
    assert np.all(weights.sum(axis=1) == 4)
    assert np.any(weights == 0)
    assert np.any(weights > 1)
    assert all(len(chunk) <= chunk_size for chunk in chunks)
    assert rng.bit_generator.state != initial_state
    assert rng.bit_generator.state == unchunked_rng.bit_generator.state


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
