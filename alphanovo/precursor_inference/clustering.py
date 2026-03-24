"""Pair-sum clustering with intensity-weighted centroid merging."""

import numpy as np


def compute_pair_sum_bins(
    mz: np.ndarray,
    intensity: np.ndarray,
    bin_width: float = 0.02,
) -> dict[int, float]:
    """Compute intensity-weighted pair-sum bins.

    Pair weights are computed as ``log1p(intensity_i) * log1p(intensity_j)``.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z array.
    intensity : np.ndarray
        Fragment intensity array.
    bin_width : float
        Bin width in Da.

    Returns
    -------
    dict[int, float]
        Mapping of bin index to summed weight.
    """
    if mz.shape != intensity.shape:
        raise ValueError("mz and intensity must have the same shape")

    n_peaks = mz.size
    if n_peaks < 2:
        return {}

    mz = mz.astype(np.float64, copy=False)
    intensity = intensity.astype(np.float64, copy=False)

    idx_i, idx_j = np.triu_indices(n_peaks, k=1)
    sums = mz[idx_i] + mz[idx_j]
    weights = np.log1p(intensity[idx_i]) * np.log1p(intensity[idx_j])
    bin_indices = (sums / bin_width).astype(np.int64)
    max_bin = int(bin_indices.max())
    weight_sums = np.bincount(bin_indices, weights=weights, minlength=max_bin + 1)
    nonzero = np.nonzero(weight_sums)[0]
    return {int(bin_idx): float(weight_sums[bin_idx]) for bin_idx in nonzero}


def merge_bins_to_clusters(
    bins: dict[int, float],
    bin_width: float = 0.02,
    ppm_tolerance: float = 20.0,
) -> list[tuple[float, float]]:
    """Merge adjacent bins into clusters with a centroid PPM constraint.

    Parameters
    ----------
    bins : dict[int, float]
        Mapping of bin index to weight.
    bin_width : float
        Bin width in Da.
    ppm_tolerance : float
        Maximum PPM difference to merge a bin into the current cluster.

    Returns
    -------
    list[tuple[float, float]]
        List of ``(centroid_mass, total_weight)`` sorted by weight descending.

    Example
    -------
    >>> from alphanovo.precursor_inference.clustering import merge_bins_to_clusters
    >>> bins = {50000: 1.0, 50001: 1.0}
    >>> clusters = merge_bins_to_clusters(bins, bin_width=0.02, ppm_tolerance=20.0)
    >>> len(clusters)
    1
    """
    if not bins:
        return []

    sorted_indices = np.array(sorted(bins.keys()), dtype=np.int64)
    weights = np.array([bins[int(bin_idx)] for bin_idx in sorted_indices], dtype=np.float64)
    centers = (sorted_indices + 0.5) * bin_width

    cluster_results: list[tuple[float, float]] = []
    current_weight = float(weights[0])
    current_centroid = float(centers[0])

    for idx in range(1, sorted_indices.size):
        bin_idx = sorted_indices[idx]
        prev_bin_idx = sorted_indices[idx - 1]
        new_center = float(centers[idx])

        is_adjacent = bin_idx - prev_bin_idx == 1
        if current_centroid == 0:
            ppm_diff = 0.0
        else:
            ppm_diff = abs(new_center - current_centroid) / current_centroid * 1e6

        if is_adjacent and ppm_diff <= ppm_tolerance:
            new_weight = current_weight + weights[idx]
            current_centroid = (current_centroid * current_weight + new_center * weights[idx]) / new_weight
            current_weight = float(new_weight)
        else:
            if current_weight > 0:
                cluster_results.append((current_centroid, current_weight))
            current_weight = float(weights[idx])
            current_centroid = new_center

    if current_weight > 0:
        cluster_results.append((current_centroid, current_weight))

    cluster_results.sort(key=lambda x: x[1], reverse=True)
    return cluster_results


def pair_sum_clusters(
    mz: np.ndarray,
    intensity: np.ndarray,
    top_k: int = 10,
    bin_width: float = 0.02,
    ppm_tolerance: float = 20.0,
) -> list[tuple[float, float]]:
    """Compute top-K centroid-merged clusters from pair sums.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z array.
    intensity : np.ndarray
        Fragment intensity array.
    top_k : int
        Number of clusters to return.
    bin_width : float
        Bin width in Da.
    ppm_tolerance : float
        PPM tolerance for centroid merging.

    Returns
    -------
    list[tuple[float, float]]
        List of ``(centroid_mass, total_weight)`` pairs.
    """
    bins = compute_pair_sum_bins(mz, intensity, bin_width=bin_width)
    clusters = merge_bins_to_clusters(bins, bin_width=bin_width, ppm_tolerance=ppm_tolerance)
    return clusters[:top_k]
