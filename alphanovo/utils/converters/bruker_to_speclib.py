"""Read Bruker timsTOF ``.d`` folders into HDF spectral libraries, one spectrum per ddaPASEF precursor."""

import ctypes
import math
import platform
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON
from alpharaw.bruker.dll import BRUKER_DLL_FILE_NAME, open_bruker_d_folder
from alpharaw.bruker.read import read_bruker_binary
from loguru import logger
from numba import njit
from numpy.polynomial import Polynomial

from alphanovo.constants.constants import FRAGMENT_MASS_TOL_PPM
from alphanovo.errors import AcquisitionNotDataDependent, InputFileError
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

MS_LEVEL_FRAGMENT = 2
MSMS_TYPE_MS1 = 0
MSMS_TYPE_DDA_PASEF = 8
COMPRESSION_TYPE_ZSTD = 2
CENTROID_HALF_WIDTH_TOF = 3
PARENT_FRAMES_PER_READ = 200

BRUKER_LIBRARY_AVAILABLE = bool(BRUKER_DLL_FILE_NAME) and platform.machine().lower() in {"x86_64", "amd64"}
CALIBRATION_FRAMES_MAX = 200
CALIBRATION_PRECURSORS_MIN = 20
CALIBRATION_WINDOW_MZ = 0.3
CALIBRATION_ERROR_PPM_MAX = 5.0
CALIBRATION_ITERATIONS_MAX = 50
CALIBRATION_ADVICE = "Read this folder on a Linux or Windows computer instead."
OTOF_CONTROL_RANGE_MARGIN_MZ = 5.0

ISOTOPE_CHARGES = (1, 2, 3, 4, 5)
ISOTOPE_MZ_TOLERANCE = 0.0125
ISOTOPE_SCORE_MARGIN_MIN = 0.1
AVERAGINE_HEAVY_ISOTOPES_PER_DA = 0.000594
ISOTOPE_GRID = np.unique(
    np.round([step / charge for charge in ISOTOPE_CHARGES for step in range(-charge, 2 * charge + 1)], 6)
)

FRAME_QUERY = "SELECT Id, Time, MsMsType, NumPeaks, NumScans, TimsId FROM Frames"
WINDOW_QUERY = """
    SELECT i.Precursor, i.Frame, i.ScanNumBegin, i.ScanNumEnd, i.IsolationMz, i.IsolationWidth,
           p.MonoisotopicMz, p.LargestPeakMz, p.Charge, p.Parent
    FROM PasefFrameMsMsInfo i JOIN Precursors p ON p.Id = i.Precursor
    ORDER BY i.Precursor, i.Frame
"""


def read_tdf_tables(folder: Path) -> tuple[dict[str, str], pd.DataFrame, pd.DataFrame]:
    """Read the metadata, frames and isolation windows of a ddaPASEF acquisition.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.

    Returns
    -------
    tuple[dict[str, str], pandas.DataFrame, pandas.DataFrame]
        Metadata of the acquisition, frames indexed by frame number, and one row per precursor and
        PASEF frame with the isolated scan range, ordered by precursor.

    Raises
    ------
    InputFileError
        If the folder holds no timsTOF data or stores it in the format of early acquisition software.
    AcquisitionNotDataDependent
        If any MS2 frame is not ddaPASEF, as in diaPASEF or prmPASEF.
    """
    database = folder / "analysis.tdf"
    if not database.is_file():
        raise InputFileError(f"{folder} holds no analysis.tdf. Of the .d folders, only Bruker timsTOF data are read.")
    with closing(sqlite3.connect(f"file:{quote(str(database), safe='')}?immutable=1", uri=True)) as connection:
        metadata = dict(connection.execute("SELECT Key, Value FROM GlobalMetadata"))
        if int(metadata["TimsCompressionType"]) != COMPRESSION_TYPE_ZSTD:
            raise InputFileError(
                f"{folder.name} stores its peaks in the format of early timsTOF software "
                f"(TimsCompressionType {metadata['TimsCompressionType']}), which is not supported. "
                "Convert it to mzML with ProteoWizard."
            )
        frames = pd.read_sql_query(FRAME_QUERY, connection, index_col="Id")
        frames_ms2 = frames["MsMsType"] != MSMS_TYPE_MS1
        frame_count_not_dependent = int((frames_ms2 & (frames["MsMsType"] != MSMS_TYPE_DDA_PASEF)).sum())
        if frame_count_not_dependent:
            raise AcquisitionNotDataDependent(
                f"{folder.name}: {frame_count_not_dependent} of {int(frames_ms2.sum())} MS2 frames are not ddaPASEF, "
                "as in a diaPASEF or prmPASEF acquisition. AlphaNovo sequences data-dependent (DDA) spectra, each "
                "from one selected precursor, so this file is not read."
            )
        if not frames_ms2.any():
            raise InputFileError(f"{folder.name} contains no MS2 frames.")
        windows = pd.read_sql_query(WINDOW_QUERY, connection)
    return metadata, frames, windows


def read_scan_ranges(
    folder: Path, frames: pd.DataFrame, scan_ranges: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode the frames that ``scan_ranges`` names and locate the peaks of each range.

    Intensities are decoded to 32 bits, because alpharaw's default of 16 bits wraps above 65535.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    frames : pandas.DataFrame
        Frames as returned by :func:`read_tdf_tables`.
    scan_ranges : pandas.DataFrame
        Rows with ``Frame``, ``ScanNumBegin`` and the exclusive ``ScanNumEnd``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Time-of-flight indices and intensities of the decoded frames, and the first and past-the-end
        position of each range in them.
    """
    frames = frames.loc[np.unique(scan_ranges["Frame"])]
    blank = frames.iloc[[0]].assign(NumPeaks=0)
    scan_starts, tof, intensity = read_bruker_binary(
        pd.concat([blank, frames]),
        str(folder),
        COMPRESSION_TYPE_ZSTD,
        max_peaks_per_scan=0,
        mmap_detector_events=True,
        empty_array_constructor_function=lambda size, dtype: np.empty(size, dtype=np.uint32),
    )
    first_scans = (frames.index.get_indexer(scan_ranges["Frame"]) + 1) * (frames["NumScans"].max() + 1)
    return (
        tof,
        intensity,
        scan_starts[first_scans + scan_ranges["ScanNumBegin"].to_numpy()],
        scan_starts[first_scans + scan_ranges["ScanNumEnd"].to_numpy()],
    )


@njit(cache=True, nogil=True)
def sum_by_tof(tof: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum the intensities of peaks with the same time-of-flight index, in increasing order of the index."""
    summed_tof = np.unique(tof)
    summed_intensity = np.zeros(len(summed_tof), dtype=np.float64)
    positions = np.searchsorted(summed_tof, tof)
    for peak in range(len(tof)):
        summed_intensity[positions[peak]] += intensity[peak]
    return summed_tof, summed_intensity


@njit(cache=True, nogil=True)
def centroid_peaks(tof: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid the summed peaks of one spectrum.

    Starting from the index that is most intense together with its direct neighbours, each centroid
    takes the unassigned indices within ``CENTROID_HALF_WIDTH_TOF``.

    Parameters
    ----------
    tof, intensity : numpy.ndarray
        Distinct time-of-flight indices in increasing order and their intensities.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Intensity-weighted time-of-flight index and summed intensity of the centroids, in increasing order.

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.utils.converters.bruker_to_speclib import centroid_peaks
    >>> centroid_peaks(np.array([10, 11, 50]), np.array([2.0, 2.0, 5.0]))
    (array([10.5, 50. ]), array([4., 5.]))
    """
    smoothed = intensity.copy()
    adjacent = np.flatnonzero(np.diff(tof) == 1)
    smoothed[adjacent] += intensity[adjacent + 1]
    smoothed[adjacent + 1] += intensity[adjacent]

    unassigned = np.ones(len(tof), dtype=np.bool_)
    centroid_tof = np.empty(len(tof), dtype=np.float64)
    centroid_intensity = np.empty(len(tof), dtype=np.float64)
    count = 0
    for apex in np.argsort(-smoothed, kind="mergesort"):
        if not unassigned[apex]:
            continue
        first = last = apex
        while first > 0 and unassigned[first - 1] and tof[apex] - tof[first - 1] <= CENTROID_HALF_WIDTH_TOF:
            first -= 1
        while last < len(tof) - 1 and unassigned[last + 1] and tof[last + 1] - tof[apex] <= CENTROID_HALF_WIDTH_TOF:
            last += 1
        unassigned[first : last + 1] = False
        centroid_intensity[count] = intensity[first : last + 1].sum()
        centroid_tof[count] = (tof[first : last + 1] * intensity[first : last + 1]).sum() / centroid_intensity[count]
        count += 1
    order = np.argsort(centroid_tof[:count])
    return centroid_tof[:count][order], centroid_intensity[:count][order]


@njit(cache=True, nogil=True)
def centroid_spectra(
    tof: np.ndarray,
    intensity: np.ndarray,
    range_starts: np.ndarray,
    range_stops: np.ndarray,
    spectrum_ranges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum the scan ranges of each spectrum and centroid the summed peaks.

    Parameters
    ----------
    tof, intensity : numpy.ndarray
        Peaks of the decoded frames.
    range_starts, range_stops : numpy.ndarray
        Positions of each scan range in the peaks.
    spectrum_ranges : numpy.ndarray
        First scan range of each spectrum, followed by the number of scan ranges.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Time-of-flight index and intensity of the centroids of :func:`centroid_peaks`, and the
        number of centroids per spectrum.
    """
    range_lengths = range_stops - range_starts
    centroid_tof = np.empty(range_lengths.sum(), dtype=np.float64)
    centroid_intensity = np.empty(range_lengths.sum(), dtype=np.float64)
    centroid_counts = np.zeros(len(spectrum_ranges) - 1, dtype=np.int64)
    stop = 0
    for spectrum in range(len(centroid_counts)):
        first_range, last_range = spectrum_ranges[spectrum], spectrum_ranges[spectrum + 1]
        peaks = np.empty(range_lengths[first_range:last_range].sum(), dtype=np.int64)
        filled = 0
        for scan_range in range(first_range, last_range):
            peaks[filled : filled + range_lengths[scan_range]] = np.arange(
                range_starts[scan_range], range_stops[scan_range]
            )
            filled += range_lengths[scan_range]
        summed_tof, summed_intensity = sum_by_tof(tof[peaks].astype(np.int64), intensity[peaks])
        spectrum_tof, spectrum_intensity = centroid_peaks(summed_tof, summed_intensity)
        start, stop = stop, stop + len(spectrum_tof)
        centroid_tof[start:stop] = spectrum_tof
        centroid_intensity[start:stop] = spectrum_intensity
        centroid_counts[spectrum] = len(spectrum_tof)
    return centroid_tof[:stop].copy(), centroid_intensity[:stop].copy(), centroid_counts


def find_selected_peaks(
    folder: Path, frames: pd.DataFrame, precursors: pd.DataFrame, rough_root: Polynomial
) -> tuple[np.ndarray, np.ndarray]:
    """Locate the MS1 peak of each precursor by its recorded m/z.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    frames : pandas.DataFrame
        Frames as returned by :func:`read_tdf_tables`.
    precursors : pandas.DataFrame
        Precursors with ``Frame``, ``ScanNumBegin``, ``ScanNumEnd`` and ``LargestPeakMz``, ordered by frame.
    rough_root : numpy.polynomial.Polynomial
        Approximate square root of the m/z as a function of the time-of-flight index.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Centroid index and recorded m/z of the precursors with a peak within ``CALIBRATION_WINDOW_MZ``.
    """
    tof, intensity, starts, stops = read_scan_ranges(folder, frames, precursors)
    peaks = []
    for start, stop, selected_mz in zip(starts, stops, precursors["LargestPeakMz"], strict=True):
        near_selected = np.abs(rough_root(tof[start:stop]) ** 2 - selected_mz) < CALIBRATION_WINDOW_MZ
        if near_selected.any():
            summed = sum_by_tof(tof[start:stop][near_selected].astype(np.int64), intensity[start:stop][near_selected])
            centroid_tof, centroid_intensity = centroid_peaks(*summed)
            peaks.append((centroid_tof[centroid_intensity.argmax()], selected_mz))
    peak_tof, recorded_mz = np.array(peaks).reshape(-1, 2).T
    return peak_tof, recorded_mz


def fit_calibration(
    folder: Path, metadata: dict[str, str], frames: pd.DataFrame, precursors: pd.DataFrame
) -> Polynomial:
    """Learn the m/z scale of an acquisition from the precursor m/z that the instrument recorded.

    The acquisition range gives a rough m/z for each time-of-flight index. It locates the peak of each
    precursor in the MS1 frame it was selected in. The square root of the recorded m/z is then fitted as a
    polynomial of the index, leaving out precursors far from the curve. One curve serves all frames.
    The ends of the acquisition range hold the curve where there are no precursors. Bruker otofControl
    records them imprecisely, so a curve of lower degree is extrapolated for its acquisitions. The curve
    inherits any difference between the recorded m/z and the calibration stored in the file.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    metadata, frames : dict[str, str], pandas.DataFrame
        Results of :func:`read_tdf_tables`.
    precursors : pandas.DataFrame
        Precursors with ``Parent``, ``ScanNumBegin``, ``ScanNumEnd`` and ``LargestPeakMz``.

    Returns
    -------
    numpy.polynomial.Polynomial
        Square root of the m/z as a function of the time-of-flight index.

    Raises
    ------
    InputFileError
        If the acquisition has too few precursors, the curve does not describe them, or two standard errors
        of an extrapolated curve exceed the fragment mass tolerance.
    """
    selected = precursors.dropna(subset="Parent").sort_values("Parent")
    selected = selected.assign(Frame=selected["Parent"].astype(int))
    parent_frames = selected["Frame"].unique()
    if len(parent_frames) > CALIBRATION_FRAMES_MAX:
        positions = np.linspace(0, len(parent_frames) - 1, CALIBRATION_FRAMES_MAX).astype(int)
        selected = selected[selected["Frame"].isin(parent_frames[positions])]
    if len(selected) < CALIBRATION_PRECURSORS_MIN:
        raise InputFileError(
            f"{folder.name} has {len(selected)} precursors to calibrate m/z with; "
            f"at least {CALIBRATION_PRECURSORS_MIN} are needed. {CALIBRATION_ADVICE}"
        )

    margin_mz = OTOF_CONTROL_RANGE_MARGIN_MZ if metadata["AcquisitionSoftware"] == "Bruker otofControl" else 0.0
    root_first = math.sqrt(float(metadata["MzAcqRangeLower"]) - margin_mz)
    root_last = math.sqrt(float(metadata["MzAcqRangeUpper"]) + margin_mz)
    tof_last = int(metadata["DigitizerNumSamples"]) + 1

    rough_root = Polynomial([root_first, (root_last - root_first) / tof_last])
    peak_tof, recorded_mz = find_selected_peaks(folder, frames, selected, rough_root)
    if len(peak_tof) < CALIBRATION_PRECURSORS_MIN:
        raise InputFileError(
            f"{folder.name}: {len(peak_tof)} of {len(selected)} precursors have an MS1 peak at their recorded m/z, "
            f"too few to calibrate m/z. {CALIBRATION_ADVICE}"
        )

    range_ends, degree = (([], []), 2) if margin_mz else (([0, tof_last], [root_first, root_last]), 3)
    fitted = np.ones(len(peak_tof), dtype=bool)
    for _ in range(CALIBRATION_ITERATIONS_MAX):
        curve = Polynomial.fit(
            np.append(peak_tof[fitted], range_ends[0]), np.append(np.sqrt(recorded_mz[fitted]), range_ends[1]), degree
        )
        error_ppm = np.abs(curve(peak_tof) ** 2 / recorded_mz - 1) * 1e6
        error_ppm_median = float(np.median(error_ppm))
        close = error_ppm < 3 * max(1.4826 * error_ppm_median, 1.5)
        if (close == fitted).all():
            break
        fitted = close
    if error_ppm_median > CALIBRATION_ERROR_PPM_MAX:
        raise InputFileError(
            f"{folder.name}: m/z cannot be calibrated from the recorded precursors; "
            f"they deviate by {error_ppm_median:.0f} ppm from the best curve. {CALIBRATION_ADVICE}"
        )
    if margin_mz:
        _, covariance = np.polyfit(peak_tof[fitted] / tof_last, np.sqrt(recorded_mz[fitted]), degree, cov=True)
        ends = np.vander([0.0, 1.0], degree + 1)
        root_errors = np.sqrt(((ends @ covariance) * ends).sum(axis=1))
        extrapolation_error_ppm = float((4e6 * root_errors / curve(np.array([0, tof_last]))).max())
        if extrapolation_error_ppm > FRAGMENT_MASS_TOL_PPM:
            raise InputFileError(
                f"{folder.name}: the precursors cover too little of the m/z range to calibrate it; "
                f"m/z would be uncertain by up to {extrapolation_error_ppm:.0f} ppm. {CALIBRATION_ADVICE}"
            )
    logger.info(
        "{}: calibrated m/z on {} recorded precursors with a median error of {:.1f} ppm.",
        folder.name,
        len(peak_tof),
        error_ppm_median,
    )
    return curve


@contextmanager
def open_library_calibration(folder: Path) -> Iterator[Callable[[np.ndarray, int], np.ndarray]]:
    """Convert time-of-flight indices to m/z with Bruker's library, as packaged by alpharaw.

    The library shares its OpenMP thread count with torch. Spectra are too small to gain from threads, so it
    is one while the folder is open and torch's own count afterwards.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.

    Yields
    ------
    collections.abc.Callable
        Function of time-of-flight indices, fractional for centroids, and their frame number.

    Raises
    ------
    InputFileError
        If the library cannot open the folder or convert the indices.
    """
    thread_count = torch.get_num_threads()
    with open_bruker_d_folder(str(folder)) as (library, handle):

        def check(success: int) -> None:
            if not success:
                message = ctypes.create_string_buffer(1024)
                library.tims_get_last_error_string(message, len(message))
                raise InputFileError(f"Bruker's library cannot read {folder}: {message.value.decode()}")

        def tof_to_mz(tof: np.ndarray, frame: int) -> np.ndarray:
            indices = np.ascontiguousarray(tof, dtype=np.float64)
            mz = np.empty_like(indices)
            double_pointer = ctypes.POINTER(ctypes.c_double)
            check(
                library.tims_index_to_mz(
                    handle, frame, indices.ctypes.data_as(double_pointer), mz.ctypes.data_as(double_pointer), len(mz)
                )
            )
            return mz

        check(handle)
        library.tims_set_num_threads(1)
        try:
            yield tof_to_mz
        finally:
            library.tims_set_num_threads(thread_count)


@contextmanager
def open_calibration(
    folder: Path, metadata: dict[str, str], frames: pd.DataFrame, precursors: pd.DataFrame
) -> Iterator[Callable[[np.ndarray, int], np.ndarray]]:
    """Convert time-of-flight indices to m/z with Bruker's library, or a learned curve where it does not run.

    The library exists for Windows and Linux on x86-64 processors.

    Parameters
    ----------
    folder, metadata, frames, precursors
        Arguments of :func:`fit_calibration`.

    Yields
    ------
    collections.abc.Callable
        Function of time-of-flight indices and their frame number.
    """
    if BRUKER_LIBRARY_AVAILABLE:
        with open_library_calibration(folder) as tof_to_mz:
            yield tof_to_mz
    else:
        curve = fit_calibration(folder, metadata, frames, precursors)
        yield lambda tof, frame: curve(tof) ** 2


def isotope_charge(mz: np.ndarray, intensity: np.ndarray, selected_mz: float) -> tuple[float, float]:
    """Read charge and monoisotopic m/z from the isotope peaks around a selected MS1 peak.

    Averagine isotope patterns of charge 1 to 5 are compared with the MS1 peaks by cosine
    similarity. The selected peak may lie up to 1 Th above the monoisotopic peak.

    Parameters
    ----------
    mz, intensity : numpy.ndarray
        MS1 peaks within the ion mobility range of the precursor.
    selected_mz : float
        m/z of the peak the instrument selected.

    Returns
    -------
    tuple[float, float]
        Charge and monoisotopic m/z. Both are ``NaN`` if fewer than two peaks fit the best charge or it
        leads the second best by less than ``ISOTOPE_SCORE_MARGIN_MIN``.

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.utils.converters.bruker_to_speclib import isotope_charge
    >>> charge, mz = isotope_charge(np.array([500.0, 500.5017, 501.0033]), np.array([10.0, 6.0, 2.0]), 500.0)
    >>> charge, round(mz, 3)
    (2, 500.0)
    """
    near_selected = np.abs(mz - selected_mz) < 2 * ISOTOPE_MZ_TOLERANCE
    if not near_selected.any():
        return np.nan, np.nan
    center = np.average(mz[near_selected], weights=intensity[near_selected])
    on_grid = np.abs(mz[:, None] - center - ISOTOPE_GRID * MASS_ISOTOPE) < ISOTOPE_MZ_TOLERANCE
    observed = intensity @ on_grid
    if np.count_nonzero(observed) < 2:
        return np.nan, np.nan

    best_by_charge = []
    for charge in ISOTOPE_CHARGES:
        steps = ISOTOPE_GRID * charge
        candidates = []
        for isotopes_below in range(charge + 1):
            monoisotopic_mz = selected_mz - isotopes_below * MASS_ISOTOPE / charge
            isotopes = np.round(steps).astype(int) + isotopes_below
            in_pattern = (np.abs(steps - np.round(steps)) < 1e-3) & (isotopes >= 0)
            heavy_isotopes_mean = AVERAGINE_HEAVY_ISOTOPES_PER_DA * charge * (monoisotopic_mz - MASS_PROTON)
            expected = np.zeros(len(ISOTOPE_GRID))
            expected[in_pattern] = [
                heavy_isotopes_mean**isotope / math.factorial(isotope) for isotope in isotopes[in_pattern]
            ]
            similarity = observed @ expected / (np.linalg.norm(observed) * np.linalg.norm(expected))
            candidates.append((similarity, charge, monoisotopic_mz, np.count_nonzero(observed[in_pattern])))
        best_by_charge.append(max(candidates))
    second, best = sorted(best_by_charge)[-2:]
    if best[0] - second[0] < ISOTOPE_SCORE_MARGIN_MIN or best[3] < 2:
        return np.nan, np.nan
    return best[1], best[2]


def impute_charges(
    folder: Path,
    frames: pd.DataFrame,
    tof_to_mz: Callable[[np.ndarray, int], np.ndarray],
    precursors: pd.DataFrame,
) -> pd.DataFrame:
    """Impute charge and monoisotopic m/z from the MS1 frame each precursor was selected in.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    frames : pandas.DataFrame
        Frames as returned by :func:`read_tdf_tables`.
    tof_to_mz : collections.abc.Callable
        Function that :func:`open_calibration` yields.
    precursors : pandas.DataFrame
        Precursors without charge, with ``Parent``, ``ScanNumBegin``, ``ScanNumEnd`` and ``LargestPeakMz``.

    Returns
    -------
    pandas.DataFrame
        ``Charge`` and ``MonoisotopicMz`` with the index of ``precursors``, ``NaN`` where the isotope
        pattern is unclear or the precursor has no parent frame.
    """
    selected = precursors.dropna(subset="Parent").sort_values("Parent")
    selected = selected.assign(Frame=selected["Parent"].astype(int))
    parent_frames = selected["Frame"].unique()
    imputed = []
    for first in range(0, len(parent_frames), PARENT_FRAMES_PER_READ):
        ranges = selected[selected["Frame"].isin(parent_frames[first : first + PARENT_FRAMES_PER_READ])]
        tof, intensity, starts, stops = read_scan_ranges(folder, frames, ranges)
        imputed += [
            isotope_charge(tof_to_mz(tof[start:stop], frame), intensity[start:stop].astype(np.float64), selected_mz)
            for start, stop, frame, selected_mz in zip(
                starts, stops, ranges["Frame"], ranges["LargestPeakMz"], strict=True
            )
        ]
    columns = ["Charge", "MonoisotopicMz"]
    return pd.DataFrame(imputed, index=selected.index, columns=columns, dtype=float).reindex(precursors.index)


class BrukerParser(BaseSpectrumConverter):
    """Read ddaPASEF acquisitions of Bruker timsTOF instruments.

    alpharaw decodes the frames and :func:`open_calibration` gives their m/z.
    Raw data carry no peptide labels, so both conversion modes give unlabeled spectra.
    """

    @staticmethod
    def is_input(path: Path) -> bool:
        """Whether ``path`` is a ``.d`` folder."""
        return path.is_dir() and path.suffix.lower() == ".d"

    @classmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> int:
        """Read one centroided MS2 spectrum per precursor of a ``.d`` folder and save them as ``<stem>.hdf``.

        The PASEF frames of a precursor are summed. ``spec_idx`` is the precursor number of the
        acquisition and ``rt`` the time of its first PASEF frame in minutes. ``precursor_mz_observed`` is the
        monoisotopic m/z. A precursor that the instrument recorded without charge and monoisotopic
        m/z gets both from its MS1 isotope pattern, marked in ``charge_imputed``. Where the pattern is unclear,
        charge stays ``NaN`` and ``precursor_mz_observed`` is the selected peak.

        Parameters
        ----------
        file_path : Path
            Path to the ``.d`` folder.
        output_folder : Path
            The folder to save the output file.
        mode : ConversionMode, optional
            Accepted for the shared converter interface.

        Returns
        -------
        int
            Number of MS2 spectra. Precursors without any fragment peak are left out with a warning.

        Raises
        ------
        AcquisitionNotDataDependent
            If the acquisition is not ddaPASEF.
        InputFileError
            If the folder holds no timsTOF data that can be read, or its m/z cannot be calibrated.
        """
        logger.info(f"Reading {file_path.name}...")
        metadata, frames, windows = read_tdf_tables(file_path)

        tof, intensity, range_starts, range_stops = read_scan_ranges(file_path, frames, windows)
        first_windows = np.flatnonzero(~windows["Precursor"].duplicated())
        fragment_tof, fragment_intensity, peak_counts = centroid_spectra(
            tof, intensity, range_starts, range_stops, np.append(first_windows, len(windows))
        )
        selected = windows.iloc[first_windows].assign(peak_count=peak_counts)
        with_peaks = selected["peak_count"] > 0
        if not with_peaks.all():
            logger.warning(f"{file_path.name}: skipped {int((~with_peaks).sum())} MS2 spectra without peaks.")
        precursors = selected[with_peaks]
        without_charge = precursors["Charge"].isna()
        fragment_stops = precursors["peak_count"].cumsum().to_numpy()
        fragment_starts = fragment_stops - precursors["peak_count"].to_numpy()
        fragment_mz = np.empty_like(fragment_tof)
        with open_calibration(file_path, metadata, frames, selected) as tof_to_mz:
            imputed = impute_charges(file_path, frames, tof_to_mz, precursors[without_charge])
            for start, stop, frame in zip(fragment_starts, fragment_stops, precursors["Frame"], strict=True):
                fragment_mz[start:stop] = tof_to_mz(fragment_tof[start:stop], frame)
        precursors = precursors.fillna(imputed)
        charge_imputed = without_charge & precursors["Charge"].notna()

        target_column, lower_offset_column, upper_offset_column = ISOLATION_WINDOW_COLUMNS
        precursor_df = pd.DataFrame(
            {
                "precursor_mz_observed": precursors["MonoisotopicMz"].fillna(precursors["LargestPeakMz"]),
                "charge": precursors["Charge"].astype(np.float64),
                "charge_imputed": charge_imputed,
                "rt": frames.loc[precursors["Frame"], "Time"].to_numpy() / 60,
                "spec_idx": precursors["Precursor"],
                "ms_level": MS_LEVEL_FRAGMENT,
                target_column: precursors["IsolationMz"],
                lower_offset_column: precursors["IsolationWidth"] / 2,
                upper_offset_column: precursors["IsolationWidth"] / 2,
                "source_file": file_path.name,
                "flat_frag_start_idx": fragment_starts,
                "flat_frag_stop_idx": fragment_stops,
                **cls.label_columns(None),
            }
        ).reset_index(drop=True)
        fragment_df = pd.DataFrame({"mz": fragment_mz, "intensity": fragment_intensity})
        logger.info(
            "{}: {} MS2 spectra; the instrument recorded no charge for {}, of which {} got it from the MS1 isotope pattern",
            file_path.name,
            len(precursor_df),
            int(without_charge.sum()),
            int(charge_imputed.sum()),
        )
        cls.save_tables(precursor_df, fragment_df, output_folder / f"{file_path.stem}.hdf")
        return len(precursor_df)


def main() -> None:
    """Convert Bruker timsTOF folders to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("Bruker timsTOF", "*.d", BrukerParser)
    app()


if __name__ == "__main__":
    main()
