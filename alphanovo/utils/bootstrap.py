"""Shared multinomial resampling, cluster means and percentile intervals."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

BATCH_SIZE = 128


@dataclass(frozen=True)
class BootstrapSettings:
    """Configure cluster resampling and interval coverage.

    Parameters
    ----------
    replicates : int, default=2000
        Number of Monte Carlo replicates, at least two.
    seed : int, default=42
        NumPy random-generator seed.
    confidence_level : float, default=0.95
        Central percentile interval coverage, strictly between zero and one.
    """

    replicates: int = 2000
    seed: int = 42
    confidence_level: float = 0.95


@dataclass(frozen=True)
class ClusterBootstrapResult:
    """Store estimates, intervals and shared cluster-bootstrap draws.

    Parameters
    ----------
    estimates : numpy.ndarray
        Observed means, one per input column.
    lower, upper : numpy.ndarray
        Percentile endpoints; unavailable intervals contain NaN.
    statuses : tuple of str
        Interval availability for each column.
    replicates : numpy.ndarray
        Sampled estimates shaped ``(replicates, columns)``.
    n_units : int
        Number of observed clusters, also the draw size of every replicate.
    """

    estimates: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    statuses: tuple[str, ...]
    replicates: np.ndarray
    n_units: int


def percentile_interval(
    samples: np.ndarray, n_units: int, *, confidence_level: float = 0.95
) -> tuple[float, float, str]:
    """Summarize bootstrap draws, keeping unavailable intervals explicit.

    Parameters
    ----------
    samples : numpy.ndarray
        One-dimensional sampled estimates.
    n_units : int
        Number of independent observed resampling units.
    confidence_level : float, default=0.95
        Central percentile interval coverage, strictly between zero and one.

    Returns
    -------
    tuple of float, float and str
        Lower endpoint, upper endpoint and interval availability status.
        Constant draws have unavailable bounds. Callers with an undefined
        direct estimate must handle that case before requesting an interval.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or len(samples) < 2 or n_units < 1:
        raise ValueError("Supply at least two scalar draws and a positive resampling-unit count.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be strictly between zero and one.")
    if n_units < 2:
        status = "insufficient_units"
    elif not np.isfinite(samples).all():
        status = "incomplete_support"
    elif np.ptp(samples) == 0:
        status = "degenerate"
    else:
        tail = (1 - confidence_level) / 2
        low, high = map(float, np.quantile(samples, [tail, 1 - tail]))
        if low < high:
            return low, high, "estimable"
        status = "degenerate"
    return float("nan"), float("nan"), status


def multinomial_weights(units_count: int, replicates_count: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Yield uniform full-size bootstrap multiplicities in replicate order.

    Parameters
    ----------
    units_count : int
        Positive number of resampling units. Each replicate draws this many
        units with replacement from the supplied universe.
    replicates_count : int
        Number of Monte Carlo replicates, at least two.
    rng : numpy.random.Generator
        Caller-owned generator, advanced in place. Reuse each yielded matrix
        across compared models or endpoints to preserve paired draws.

    Yields
    ------
    numpy.ndarray
        Integer multiplicities shaped ``(batch_replicates, units_count)``, at most
        ``BATCH_SIZE`` replicates each. The concatenated batches equal a single
        ``rng.multinomial(units_count, probabilities, size=replicates_count)`` call.
        Every replicate sums to ``units_count``. Reductions, weighting and
        empty-denominator conventions belong to the caller.
    """
    if units_count < 1 or replicates_count < 2:
        raise ValueError("Require positive units and at least two bootstrap replicates.")
    probabilities = np.full(units_count, 1.0 / units_count)
    for start in range(0, replicates_count, BATCH_SIZE):
        yield rng.multinomial(units_count, probabilities, size=min(BATCH_SIZE, replicates_count - start))


def cluster_bootstrap(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    settings: BootstrapSettings = BootstrapSettings(),
    scale: float = 1.0,
) -> ClusterBootstrapResult:
    """Bootstrap observation-weighted means with shared full-size cluster draws.

    Parameters
    ----------
    values : numpy.ndarray
        Finite numeric or boolean observations shaped ``(observations, columns)``.
    cluster_ids : numpy.ndarray
        One cluster identity per observation. Equal identities are resampled together.
    settings : BootstrapSettings
        Replicate count, RNG seed and confidence level.
    scale : float, default=1.0
        Positive multiplier applied to observed and sampled estimates.

    Returns
    -------
    ClusterBootstrapResult
        Observed estimates and intervals. Every column shares the same draws.
        Each replicate draws the full observed cluster count with replacement;
        its observation count can vary.
    """
    values, cluster_ids = np.asarray(values), np.asarray(cluster_ids)
    if values.ndim != 2 or not all(values.shape) or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError("Values must be a nonempty finite observation-by-column array.")
    if cluster_ids.shape != (len(values),):
        raise ValueError("Supply numeric observations and one cluster identity per observation.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Use a finite positive scale.")
    _, membership, counts = np.unique(cluster_ids, return_inverse=True, return_counts=True)
    totals = np.zeros((len(counts), values.shape[1]))
    np.add.at(totals, membership, values)
    estimates = totals.sum(axis=0) / len(values) * scale
    draws = np.empty((settings.replicates, values.shape[1]))
    start = 0
    for weights in multinomial_weights(len(counts), settings.replicates, np.random.default_rng(settings.seed)):
        stop = start + len(weights)
        draws[start:stop] = (weights @ totals) / (weights @ counts)[:, None] * scale
        start = stop
    intervals = [
        percentile_interval(draws[:, column], len(counts), confidence_level=settings.confidence_level)
        for column in range(values.shape[1])
    ]
    return ClusterBootstrapResult(
        estimates,
        np.asarray([interval[0] for interval in intervals]),
        np.asarray([interval[1] for interval in intervals]),
        tuple(interval[2] for interval in intervals),
        draws,
        len(counts),
    )
