"""Shared multinomial resampling, paired cluster means and percentile intervals."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapSettings:
    """Configure cluster resampling and interval coverage.

    Parameters
    ----------
    replicates : int, default=2000
        Number of Monte Carlo replicates, at least two.
    seed : int, default=42
        NumPy random-generator seed.
    chunk_size : int, default=32
        Positive bound on replicate multiplicity vectors held together.
    confidence_level : float, default=0.95
        Central percentile interval coverage, strictly between zero and one.
    """

    replicates: int = 2000
    seed: int = 42
    chunk_size: int = 32
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if type(self.replicates) is not int or self.replicates < 2:
            raise ValueError("Use at least two integer bootstrap replicates.")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("Use a positive integer bootstrap chunk size.")
        if not 0 < self.confidence_level < 1:
            raise ValueError("Confidence level must be strictly between zero and one.")


@dataclass(frozen=True)
class ClusterBootstrapResult:
    """Store estimates, intervals and shared cluster-bootstrap draws.

    Parameters
    ----------
    estimates : numpy.ndarray
        Observed means or paired differences, one per input column.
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
    samples: np.ndarray, n_units: int, *, reference: bool = False, confidence_level: float = 0.95
) -> tuple[float, float, str]:
    """Summarize bootstrap draws, keeping unavailable intervals explicit.

    Parameters
    ----------
    samples : numpy.ndarray
        One-dimensional sampled estimates.
    n_units : int
        Number of independent observed resampling units.
    reference : bool, default=False
        Whether this is a structurally zero difference against itself.
    confidence_level : float, default=0.95
        Central percentile interval coverage, strictly between zero and one.

    Returns
    -------
    tuple of float, float and str
        Lower endpoint, upper endpoint and interval availability status.
        Constant draws have unavailable bounds, except a structural reference
        difference, whose bounds are exactly zero. Callers with an undefined
        direct estimate must handle that case before requesting an interval.
    """
    samples = np.asarray(samples)
    if samples.ndim != 1 or len(samples) < 2 or n_units < 1:
        raise ValueError("Supply at least two scalar draws and a positive resampling-unit count.")
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be strictly between zero and one.")
    if reference:
        return 0.0, 0.0, "reference"
    if n_units < 2:
        status = "insufficient_units"
    elif not np.isfinite(samples).all():
        status = "incomplete_support"
    elif np.ptp(samples) == 0:
        status = "degenerate"
    else:
        quantiles = [(100 - 100 * confidence_level) / 200, (100 + 100 * confidence_level) / 200]
        low, high = map(float, np.quantile(samples, quantiles))
        if low < high:
            return low, high, "estimable"
        status = "degenerate"
    return float("nan"), float("nan"), status


def multinomial_weights(
    units_count: int, replicates_count: int, rng: np.random.Generator, *, chunk_size: int = 32
) -> Iterator[np.ndarray]:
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
    chunk_size : int, default=32
        Maximum number of replicate multiplicity vectors yielded together.

    Yields
    ------
    numpy.ndarray
        Integer multiplicities shaped ``(chunk_replicates, units_count)``.
        Every replicate sums to ``units_count``. Reductions, weighting and
        empty-denominator conventions belong to the caller.
    """
    if type(units_count) is not int or units_count < 1:
        raise ValueError("Use a positive integer resampling-unit count.")
    if type(replicates_count) is not int or replicates_count < 2:
        raise ValueError("Use at least two integer bootstrap replicates.")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Use a positive integer bootstrap chunk size.")
    probabilities = np.full(units_count, 1.0 / units_count)
    for start in range(0, replicates_count, chunk_size):
        size = min(chunk_size, replicates_count - start)
        weights = rng.multinomial(units_count, probabilities, size=size)
        assert weights.shape == (size, units_count)
        assert np.all(weights.sum(axis=1) == units_count)
        yield weights


def _resample(counts: np.ndarray, totals: np.ndarray, settings: BootstrapSettings, *, scale: float) -> np.ndarray:
    n_units = len(counts)
    draws = np.empty((settings.replicates, totals.shape[1]))
    rng = np.random.default_rng(settings.seed)
    start = 0
    for weights in multinomial_weights(n_units, settings.replicates, rng, chunk_size=settings.chunk_size):
        stop = start + len(weights)
        denominators = weights @ counts
        assert np.all(denominators > 0)
        draws[start:stop] = (weights @ totals) / denominators[:, None] * scale
        start = stop
    assert start == settings.replicates
    return draws


def cluster_bootstrap(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    reference: int | None = None,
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
    reference : int or None, default=None
        Column subtracted from every column before estimating paired differences.
        None estimates absolute means.
    settings : BootstrapSettings
        Replicate count, RNG seed, memory bound and confidence level.
    scale : float, default=1.0
        Positive multiplier applied to observed and sampled estimates.

    Returns
    -------
    ClusterBootstrapResult
        Observed estimates and paired intervals. Each replicate draws the full
        observed cluster count with replacement; its observation count can vary.
    """
    values, cluster_ids = np.asarray(values), np.asarray(cluster_ids)
    if values.ndim != 2 or not all(values.shape) or values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError("Values must be a nonempty finite observation-by-column array.")
    if cluster_ids.shape != (len(values),):
        raise ValueError("Supply numeric observations and one cluster identity per observation.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Use a finite positive scale.")
    if reference is not None and (type(reference) is not int or not 0 <= reference < values.shape[1]):
        raise ValueError("The reference must identify an input column.")
    _, membership, counts = np.unique(cluster_ids, return_inverse=True, return_counts=True)
    totals = np.zeros((len(counts), values.shape[1]), dtype=np.int64 if values.dtype == np.bool_ else np.float64)
    np.add.at(totals, membership, values)
    if reference is not None:
        totals = totals - totals[:, reference, None]
    estimates = totals.sum(axis=0) / len(values) * scale
    draws = _resample(counts, totals, settings, scale=scale)
    intervals = [
        percentile_interval(
            draws[:, column], len(counts), reference=column == reference, confidence_level=settings.confidence_level
        )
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
