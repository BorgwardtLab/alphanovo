"""Match observed spectrum peaks to AlphaBase's theoretical fragment matrices."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np
from numba import njit


class TheoreticalFragments(NamedTuple):
    """Dense m/z rows per peptidoform and charge, with slices into the grouped candidate indices."""

    mz: np.ndarray
    bounds: np.ndarray
    candidate_indices: np.ndarray
    candidate_offsets: np.ndarray


class ObservedSpectra(NamedTuple):
    """Observed peak arrays and a (start, stop) pair for each candidate."""

    mz: np.ndarray
    intensity: np.ndarray
    bounds: np.ndarray


class CandidateOffsets(NamedTuple):
    """Cumulative per-candidate counts of cleavage sites and of observed peaks retained for export.

    Each array starts at zero, so candidate ``i`` owns ``bonds[i]:bonds[i + 1]``.
    ``peaks`` is empty when no peaks are retained.
    """

    bonds: np.ndarray
    peaks: np.ndarray


class FragmentAnnotations(NamedTuple):
    """Per-candidate metrics and intensity sums, covered bonds, and optional dense cell indices and ppm errors per peak.

    ``metrics`` columns are sequence coverage, Gini, normalized count and mass accuracy.
    ``intensity_sums`` columns are matched and total intensity, the PIF numerator and denominator.
    """

    metrics: np.ndarray
    intensity_sums: np.ndarray
    covered_bonds: np.ndarray
    matched_cells: np.ndarray
    mass_errors: np.ndarray

    def pif(self, intensity_dtype: np.dtype) -> np.ndarray:
        """Divide matched by total peak intensity in the source precision, as AlphaBase does."""
        matched, total = self.intensity_sums.T.astype(intensity_dtype, copy=False)
        nonzero = total != 0
        fraction = np.divide(matched, total, out=np.zeros_like(total), where=nonzero)
        # AlphaBase returns a Python float for empty or zero-total spectra,
        # promoting the entire column when one of those rows is present.
        return fraction if nonzero.all() else fraction.astype(np.float64)


@njit
def _pairwise_sum(values: np.ndarray) -> float:
    """Preserve NumPy's floating-point reduction order in PIF and Gini."""
    size = len(values)
    if size < 8:
        return values.sum()
    if size > 128:
        middle = size // 2 // 8 * 8
        return _pairwise_sum(values[:middle]) + _pairwise_sum(values[middle:])

    lanes = values[:8].copy()
    aligned = size - size % 8
    for offset in range(8, aligned, 8):
        for lane in range(8):
            lanes[lane] += values[offset + lane]
    total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
    for i in range(aligned, size):
        total += values[i]
    return total


@njit
def _sorted_fragments(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # AlphaBase masks invalid charges with zero. Sorting the filtered, row-major
    # array with Numba's argsort also reproduces its tie order for isobaric ions.
    masses = matrix.flatten()
    cells = np.flatnonzero(masses != 0)
    masses = masses[cells]
    order = np.argsort(masses)
    return masses[order], cells[order]


@njit
def _match_peaks(masses: np.ndarray, cells: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the nearest ion within 20 ppm, retaining the right neighbor on ties."""
    matches = np.full(len(observed), -1, dtype=np.int32)
    errors = np.full(len(observed), np.inf, dtype=np.float32)
    right = 0
    for i, mz in enumerate(observed):
        # Spectra normally arrive sorted. Restore the insertion point if a peak is out of order.
        if right and mz <= masses[right - 1]:
            right = np.searchsorted(masses, mz)
        while right < len(masses) and masses[right] < mz:
            right += 1
        best = np.inf
        for neighbor in (right, right - 1):
            if 0 <= neighbor < len(masses):
                error = abs(mz - masses[neighbor]) / masses[neighbor] * 1e6
                if error <= 20 and error < best:
                    matches[i] = cells[neighbor]
                    errors[i] = error
                    best = error
    return matches, errors


@njit(error_model="numpy")
def _gini(intensity: np.ndarray) -> float:
    if _pairwise_sum(intensity) == 0:
        return 1.0
    ordered = np.sort(intensity)
    size = len(ordered)
    weights = np.arange(1, size + 1, dtype=np.float64)
    denominator = np.float32(size) * _pairwise_sum(ordered)
    return (2 * _pairwise_sum(weights * ordered)) / denominator - ((size + 1) / size)


@njit
def _precursor_metrics(
    intensity: np.ndarray,
    cells: np.ndarray,
    errors: np.ndarray,
    shape: tuple[int, int],
) -> tuple[tuple[float, float, float, float], np.ndarray, tuple[float, float]]:
    """PIF and mass accuracy use all matched peaks. Coverage, count and Gini use dense cells."""
    matched = cells >= 0
    dense = np.zeros(shape[0] * shape[1], dtype=np.float32)
    for i in np.flatnonzero(matched):
        dense[cells[i]] = intensity[i]  # Dense cells retain the last matching observed peak.

    intensity_sums = (_pairwise_sum(intensity[matched]), _pairwise_sum(intensity))
    finite_errors = errors[np.isfinite(errors)]
    accuracy = np.median(finite_errors) if len(finite_errors) else np.inf
    covered = np.empty(shape[0], dtype=np.bool_)
    for site, row in enumerate(dense.reshape(shape)):
        covered[site] = _pairwise_sum(np.where(np.isnan(row), np.float32(0), row)) > 0
    coverage = covered.mean() if len(covered) else np.nan
    count = np.count_nonzero(dense > 0) / len(covered) if len(covered) else np.nan
    return (coverage, _gini(dense), count, accuracy), covered, intensity_sums


@njit(cache=True, nogil=True)
def _annotate_groups(
    fragments: TheoreticalFragments,
    spectra: ObservedSpectra,
    offsets: CandidateOffsets,
    output: FragmentAnnotations,
    groups: np.ndarray,
) -> None:
    for group in groups:
        start, stop = fragments.bounds[group]
        sorted_mz, sorted_cells = _sorted_fragments(fragments.mz[start:stop])
        shape = (stop - start, fragments.mz.shape[1])
        for i in fragments.candidate_indices[
            fragments.candidate_offsets[group] : fragments.candidate_offsets[group + 1]
        ]:
            lo, hi = spectra.bounds[i]
            cells, errors = _match_peaks(sorted_mz, sorted_cells, spectra.mz[lo:hi])
            values, covered, sums = _precursor_metrics(spectra.intensity[lo:hi], cells, errors, shape)
            output.metrics[i] = values
            output.intensity_sums[i] = sums
            output.covered_bonds[offsets.bonds[i] : offsets.bonds[i + 1]] = covered
            if len(offsets.peaks):
                output.matched_cells[offsets.peaks[i] : offsets.peaks[i + 1]] = cells
                output.mass_errors[offsets.peaks[i] : offsets.peaks[i + 1]] = errors


def _annotation_workers(n_groups: int) -> int:
    """Return the annotation thread count.

    Annotation is single-threaded unless ``OMP_NUM_THREADS`` requests more threads.
    The request is capped by the SLURM CPU allocation, the process CPU affinity and
    the number of peptidoform groups.
    """
    requested = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", requested))
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(requested, allocated, available, n_groups)


def annotate_fragments(
    fragments: TheoreticalFragments,
    spectra: ObservedSpectra,
    offsets: CandidateOffsets,
) -> FragmentAnnotations:
    """Match each candidate once, retaining per-peak assignments only for HDF export.

    Parameters
    ----------
    fragments : TheoreticalFragments
        AlphaBase m/z matrices grouped by peptidoform and precursor charge.
    spectra : ObservedSpectra
        Source peaks in acquisition order and a source slice for each candidate.
    offsets : CandidateOffsets
        Per-candidate slices into the covered-bond and retained-peak outputs.

    Returns
    -------
    FragmentAnnotations
        Matched and total intensity sums for PIF, sequence coverage, Gini,
        normalized count and mass accuracy, with bond coverage and optional peak assignments.
    """
    n_candidates = len(spectra.bounds)
    retained_size = offsets.peaks[-1] if len(offsets.peaks) else 0
    output = FragmentAnnotations(
        np.empty((n_candidates, 4), dtype=np.float64),
        np.empty((n_candidates, 2), dtype=np.float64),
        np.empty(offsets.bonds[-1], dtype=np.bool_),
        np.empty(retained_size, dtype=np.int32),
        np.empty(retained_size, dtype=np.float32),
    )
    groups = np.arange(len(fragments.bounds))
    annotate = partial(_annotate_groups, fragments, spectra, offsets, output)
    workers = _annotation_workers(len(groups))
    if workers <= 1:
        annotate(groups)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(annotate, np.array_split(groups, workers)))
    return output
