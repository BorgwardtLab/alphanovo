"""Native batching around AlphaBase's unchanged typed-fragment annotator."""

import numba
import numpy as np
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from alphabase.spectral_library.annotate import annotate_spectrum


@numba.njit(nogil=True)
def compatible_fragment_rows(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    masses: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    observed_mz: np.ndarray,
    columns: np.ndarray,
    offsets: np.ndarray,
    ppm: float,
) -> np.ndarray:
    """Verify each owner-addressed theoretical spectrum with package annotation.

    Parameters
    ----------
    masses : numpy.ndarray
        AlphaBase dense theoretical fragment matrix, without precision changes.
    starts, stops : numpy.ndarray
        Half-open row ranges for each candidate in its current dataframe order.
    observed_mz : numpy.ndarray
        Source-owned observed constraints, concatenated by ion type/charge.
    columns : numpy.ndarray
        Corresponding dense matrix column for each group.
    offsets : numpy.ndarray
        Half-open group boundaries into observed_mz, including final boundary.
    ppm : float
        Passed unchanged to the package annotator.

    Returns
    -------
    numpy.ndarray
        Boolean complete fragment-compatibility decision per candidate. This
        function supplies no precursor, chemical, or rewrite-reachability proof.
    """
    compatible = np.ones(len(starts), dtype=np.bool_)
    maximum = 0
    for candidate in range(len(starts)):
        maximum = max(maximum, stops[candidate] - starts[candidate])
    # Metadata is immaterial to this boolean result; zero is a valid type,
    # while the dependency's sentinel is reserved for unmatched peaks.
    metadata = np.zeros(maximum, dtype=np.uint8)
    for candidate in range(len(starts)):
        start, stop = starts[candidate], stops[candidate]
        for group in range(len(columns)):
            theoretical = masses[start:stop, columns[group]]
            for value in theoretical:
                if value <= 0:
                    theoretical = theoretical[theoretical > 0]
                    break
            annotation = annotate_spectrum(
                observed_mz[offsets[group] : offsets[group + 1]],
                theoretical,
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                metadata[: len(theoretical)],
                mass_error_ppm=ppm,
            )
            for ion_type in annotation[0]:
                if ion_type == UNANNOTATED_TYPE:
                    compatible[candidate] = False
                    break
            if not compatible[candidate]:
                break
    return compatible
