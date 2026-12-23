"""Measure predicted fragments in a recorded MS2 spectrum or a series of scans."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from alphanovo.constants.constants import AMINO_ACIDS
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED

MS_LEVEL_FRAGMENT = 2


def discovery_targets(report: Path, sequence: str) -> pd.DataFrame:
    """Find the retained spectra for an exact, unmodified de novo prediction.

    Parameters
    ----------
    report : pathlib.Path
        The discovery report's ``spectra.tsv``. Relative prediction paths are
        relative to the directory where discovery was run.
    sequence : str
        Amino acids as predicted, preserving the model's I/L spelling.

    Returns
    -------
    pandas.DataFrame
        One precursor per retained spectrum with its spectrum file and ID.
    """
    if not sequence or not set(sequence).issubset(AMINO_ACIDS):
        raise ValueError("Use an unmodified peptide sequence in uppercase")
    columns = ["predictions", "source_file", "spec_idx", "prec_charge", PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    rows = pd.read_table(report, usecols=columns, keep_default_na=False)
    hits = rows.loc[rows[PREDICTION_COLUMN_PEPTIDE_MODIFIED] == sequence]
    if hits.empty:
        raise ValueError(f"No spectra for the exact prediction {sequence} in {report}")
    charges = pd.to_numeric(hits.prec_charge)
    if not ((charges > 0) & (charges % 1 == 0)).all():
        raise ValueError(f"Expected a positive integer precursor charge for every {sequence} spectrum")
    return pd.DataFrame(
        {
            "sequence": sequence,
            "mods": "",
            "mod_sites": "",
            "charge": charges.astype(int),
            "source_file": hits.source_file,
            "spec_idx": hits.spec_idx,
            "spectrum_file": [
                str(Path(row.predictions).parent / "spectra" / f"{Path(row.source_file).stem}.hdf")
                for row in hits.itertuples()
            ],
        }
    )


def read_dda_spectrum(path: Path, spec_idx: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one Thermo scan or Bruker precursor from AlphaNovo's spectrum cache.

    Parameters
    ----------
    path : pathlib.Path
        HDF spectral library from inference.
    spec_idx : int
        Spectrum identifier within this acquisition, independent of row order.

    Returns
    -------
    peaks, scans : pandas.DataFrame
        Centroid peaks and a single scan for :func:`measure_fragments`.
    """
    with h5py.File(path) as hdf:
        precursors = hdf["library/precursor_df"]
        rows = np.flatnonzero(precursors["spec_idx"][:] == spec_idx)
        if len(rows) != 1:
            raise ValueError(f"Expected one spectrum with spec_idx {spec_idx} in {path}, found {len(rows)}")
        i = rows.item()
        interval = slice(precursors["flat_frag_start_idx"][i], precursors["flat_frag_stop_idx"][i])
        fragments = hdf["library/fragment_df"]
        peaks = pd.DataFrame({key: fragments[key][interval] for key in ("mz", "intensity")})
        scans = pd.DataFrame({"rt": [precursors["rt"][i]], "peak_start_idx": [0], "peak_stop_idx": [len(peaks)]})
    return peaks.sort_values("mz", ignore_index=True), scans


def select_scans(spectrum_df: pd.DataFrame, precursor_mz: float, rt_start: float, rt_stop: float) -> pd.DataFrame:
    """Select the MS2 scans in a retention time window that isolate a precursor.

    Selection by isolation window needs no repeating acquisition cycle, so it applies to targeted
    (PRM) runs as well as DIA. Where isolation windows overlap, only the window centred closest to
    the precursor is used, so that every scan of a chromatogram has the same isolation.

    Parameters
    ----------
    spectrum_df : pandas.DataFrame
        alpharaw spectrum table with ``ms_level``, ``rt`` in minutes, ``isolation_lower_mz`` and
        ``isolation_upper_mz``.
    precursor_mz : float
        Precursor m/z.
    rt_start, rt_stop : float
        Retention time window in minutes.

    Returns
    -------
    pandas.DataFrame
        The selected rows of ``spectrum_df``.

    Raises
    ------
    ValueError
        If no MS2 scan in the window isolates the precursor.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.utils.fragment_evidence import select_scans
    >>> spectra = pd.DataFrame(
    ...     {
    ...         "ms_level": [1, 2, 2, 2],
    ...         "rt": [5.0, 5.0, 5.1, 9.0],
    ...         "isolation_lower_mz": [-1.0, 499.0, 501.0, 499.0],
    ...         "isolation_upper_mz": [-1.0, 501.0, 503.0, 501.0],
    ...     }
    ... )
    >>> select_scans(spectra, 500.2, 4.0, 6.0).index.tolist()
    [1]
    """
    scans = spectrum_df[
        (spectrum_df.ms_level == MS_LEVEL_FRAGMENT)
        & spectrum_df.rt.between(rt_start, rt_stop)
        & (spectrum_df.isolation_lower_mz <= precursor_mz)
        & (spectrum_df.isolation_upper_mz >= precursor_mz)
    ]
    if scans.empty:
        raise ValueError(f"No MS2 scan isolates m/z {precursor_mz:.4f} between {rt_start} and {rt_stop} min")
    window_center_mz = ((scans.isolation_lower_mz + scans.isolation_upper_mz) / 2).round(2)
    return scans[window_center_mz == window_center_mz.loc[(window_center_mz - precursor_mz).abs().idxmin()]]


def measure_fragments(
    peak_df: pd.DataFrame, scans: pd.DataFrame, fragments: pd.DataFrame, tolerance_ppm: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract every predicted fragment from every scan as the tallest peak within the tolerance.

    Predicted fragments without signal are kept with an observed intensity of zero, so a comparison
    with the prediction counts them. Fragments outside the recorded m/z range are left out, because
    these scans could not have shown them.

    Parameters
    ----------
    peak_df : pandas.DataFrame
        alpharaw peak table with ``mz``, ascending within each scan, and ``intensity``.
    scans : pandas.DataFrame
        Scans from :func:`select_scans` with ``rt``, ``peak_start_idx`` and ``peak_stop_idx``.
    fragments : pandas.DataFrame
        Predicted fragments with their label ``fragment``, ``library_mz`` and ``predicted_intensity``.
    tolerance_ppm : float
        Largest accepted distance from ``library_mz``.

    Returns
    -------
    fragments : pandas.DataFrame
        The fragments within the recorded m/z range with ``observed_intensity`` summed over the scans,
        and the measured ``apex_mz``, retention time ``apex_rt_min`` and mass error ``apex_ppm``
        of their most intense scan.
    xic : pandas.DataFrame
        ``rt_min`` and one intensity column per fragment label, one row per scan.

    Raises
    ------
    ValueError
        If no predicted fragment has signal.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.utils.fragment_evidence import measure_fragments
    >>> peaks = pd.DataFrame({"mz": [100.0, 200.001, 300.0, 100.0, 300.0], "intensity": [5.0, 7.0, 1.0, 9.0, 1.0]})
    >>> scans = pd.DataFrame({"rt": [5.0, 5.1], "peak_start_idx": [0, 3], "peak_stop_idx": [3, 5]})
    >>> predicted = pd.DataFrame(
    ...     {
    ...         "fragment": ["b1(+1)", "y1(+1)", "y2(+1)"],
    ...         "library_mz": [100.0, 200.0, 250.0],
    ...         "predicted_intensity": [1.0, 0.5, 0.2],
    ...     }
    ... )
    >>> fragments, xic = measure_fragments(peaks, scans, predicted, tolerance_ppm=20)
    >>> fragments.observed_intensity.tolist(), fragments.apex_ppm.round(1).tolist()
    ([14.0, 7.0, 0.0], [0.0, 5.0, nan])
    >>> xic["b1(+1)"].tolist()
    [5.0, 9.0]
    """
    peak_mz, peak_intensity = peak_df.mz.to_numpy(), peak_df.intensity.to_numpy()
    spectra = [
        (peak_mz[start:stop], peak_intensity[start:stop])
        for start, stop in zip(scans.peak_start_idx, scans.peak_stop_idx, strict=True)
    ]
    recorded = [mz for mz, _ in spectra if len(mz)]
    if not recorded:
        raise ValueError("The selected scans hold no peaks")
    in_range = fragments.library_mz.between(min(mz[0] for mz in recorded), max(mz[-1] for mz in recorded))
    fragments = fragments[in_range].reset_index(drop=True)
    library_mz = fragments.library_mz.to_numpy(dtype=np.float64)

    intensity = np.zeros((len(spectra), len(library_mz)))
    observed_mz = np.full(intensity.shape, np.nan)
    for scan, (mz, height) in enumerate(spectra):
        first = np.searchsorted(mz, library_mz * (1 - tolerance_ppm * 1e-6))
        last = np.searchsorted(mz, library_mz * (1 + tolerance_ppm * 1e-6), side="right")
        for index in np.flatnonzero(last > first):
            peak = first[index] + height[first[index] : last[index]].argmax()
            intensity[scan, index] = height[peak]
            observed_mz[scan, index] = mz[peak]
    if not intensity.any():
        raise ValueError(f"None of the {len(library_mz)} predicted fragments has signal within {tolerance_ppm} ppm")

    apex = intensity.argmax(axis=0)
    observed = intensity.sum(axis=0)
    fragments["observed_intensity"] = observed
    fragments["apex_rt_min"] = np.where(observed > 0, scans.rt.to_numpy()[apex], np.nan)
    fragments["apex_mz"] = observed_mz[apex, np.arange(len(library_mz))]
    fragments["apex_ppm"] = (fragments.apex_mz / library_mz - 1) * 1e6
    xic = pd.DataFrame(intensity, columns=fragments.fragment.to_list())
    xic.insert(0, "rt_min", scans.rt.to_numpy())
    return fragments, xic
