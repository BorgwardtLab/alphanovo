"""Read Bruker timsTOF ``.d`` folders into HDF spectral libraries, one spectrum per ddaPASEF precursor."""

import ctypes
import math
import platform
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import torch
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON
from alpharaw.bruker.dll import BRUKER_DLL_FILE_NAME, open_bruker_d_folder
from alpharaw.bruker.read import read_bruker_binary
from alphatims.bruker import centroid_spectra, set_precursor, trim_spectra
from loguru import logger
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
CENTROID_WINDOW_TOF = 5
PARENT_FRAMES_PER_READ = 200

BRUKER_LIBRARY_AVAILABLE = bool(BRUKER_DLL_FILE_NAME) and platform.machine().lower() in {"x86_64", "amd64"}
CALIBRATION_FRAMES_MAX = 200
CALIBRATION_PRECURSORS_MIN = 20
CALIBRATION_WINDOW_MZ = 0.3
CALIBRATION_ERROR_PPM_MAX = 5.0
CALIBRATION_ITERATIONS_MAX = 50
CALIBRATION_RANGE_POINTS = 200
CALIBRATION_ADVICE = "Read this folder on a Linux or Windows computer instead."
OTOF_CONTROL_RANGE_MARGIN_MZ = 5.0

CHARGE_MAX = 5
ISOTOPE_MZ_TOLERANCE = 0.0125
ISOTOPE_SCORE_MARGIN_MIN = 0.1
AVERAGINE_HEAVY_ISOTOPES_PER_DA = 0.000594
ISOTOPE_GRID = np.unique(
    [round(step / charge, 6) for charge in range(1, CHARGE_MAX + 1) for step in range(-charge, 2 * charge + 1)]
)
CHARGES, ISOTOPES_BELOW = np.array(
    [(charge, below) for charge in range(1, CHARGE_MAX + 1) for below in range(charge + 1)]
).T
ISOTOPES = np.round(ISOTOPE_GRID * CHARGES[:, None], 3) + ISOTOPES_BELOW[:, None]
ISOTOPE_WEIGHTS = np.array(
    [[1 / math.factorial(int(n)) if n >= 0 and n.is_integer() else 0.0 for n in row] for row in ISOTOPES.tolist()]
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
        If the folder contains no timsTOF data, or data in the format of early acquisition software.
    AcquisitionNotDataDependent
        If any MS2 frame is not ddaPASEF, as in diaPASEF or prmPASEF.
    """
    database = folder / "analysis.tdf"
    if not database.is_file():
        raise InputFileError(
            f"{folder} has no analysis.tdf. AlphaNovo reads only .d folders from Bruker timsTOF instruments."
        )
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
    """Decode the frames in ``scan_ranges`` and find the peaks of each range.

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


def read_spectra(
    folder: Path, frames: pd.DataFrame, windows: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum the PASEF frames of each precursor and centroid the summed spectra with alphatims.

    ``alphatims.bruker.TimsTOF.index_precursors`` returns the same spectra, but also loads all MS1 frames.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    frames, windows : pandas.DataFrame
        Frames and isolation windows as returned by :func:`read_tdf_tables`.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Time-of-flight indices and intensities of all centroids, and the position of the first centroid of
        each precursor followed by the number of centroids.
    """
    tof, intensity, starts, stops = read_scan_ranges(folder, frames, windows)
    first_windows = np.append(np.flatnonzero(~windows["Precursor"].duplicated()), len(windows))
    summed_starts = np.append(0, np.cumsum(stops - starts))[first_windows]
    summed_tof = np.empty(summed_starts[-1], dtype=np.uint32)
    summed_intensity = np.empty(summed_starts[-1], dtype=np.float64)
    spectra = range(len(first_windows) - 1)
    peak_counts = np.zeros(len(spectra), dtype=np.int64)
    set_precursor(
        spectra,
        2 * np.arange(len(windows)),
        first_windows,
        np.column_stack([starts, stops]).ravel(),
        tof,
        intensity,
        summed_tof,
        summed_intensity,
        summed_starts,
        peak_counts,
    )
    del tof, intensity
    centroid_spectra(spectra, summed_starts, peak_counts, summed_tof, summed_intensity, CENTROID_WINDOW_TOF)
    centroid_starts = np.append(0, np.cumsum(peak_counts))
    centroid_tof = np.empty(centroid_starts[-1], dtype=np.uint32)
    centroid_intensity = np.empty(centroid_starts[-1], dtype=np.float64)
    trim_spectra(
        spectra, summed_tof, summed_intensity, summed_starts, centroid_tof, centroid_intensity, centroid_starts
    )
    return centroid_tof, centroid_intensity, centroid_starts


def read_parent_peaks(
    folder: Path, frames: pd.DataFrame, precursors: pd.DataFrame
) -> Iterator[tuple[Any, np.ndarray, np.ndarray]]:
    """Read the MS1 peaks around each precursor from the frame it was selected in.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    frames, precursors : pandas.DataFrame
        Frames, and one window per precursor, from :func:`read_tdf_tables`.

    Yields
    ------
    tuple[Any, numpy.ndarray, numpy.ndarray]
        Row of the precursor with its MS1 frame as ``Frame``, and the time-of-flight indices and intensities within
        its ion mobility range. Precursors without a parent frame are left out.
    """
    selected = precursors.dropna(subset="Parent").sort_values("Parent")
    selected = selected.assign(Frame=selected["Parent"].astype(int))
    parent_frames = selected["Frame"].unique()
    for first in range(0, len(parent_frames), PARENT_FRAMES_PER_READ):
        ranges = selected[selected["Frame"].isin(parent_frames[first : first + PARENT_FRAMES_PER_READ])]
        tof, intensity, starts, stops = read_scan_ranges(folder, frames, ranges)
        for precursor, start, stop in zip(ranges.itertuples(), starts, stops, strict=True):
            yield precursor, tof[start:stop], intensity[start:stop]


def calibration_uncertainty_ppm(curve: Polynomial, tof: np.ndarray, root_mz: np.ndarray, tof_last: int) -> float:
    """Estimate how well a fitted curve is determined across the acquisition range.

    Parameters
    ----------
    curve : numpy.polynomial.Polynomial
        Square root of the m/z as a function of the time-of-flight index.
    tof, root_mz : numpy.ndarray
        Points the curve was fitted to.
    tof_last : int
        Last index of the acquisition range, which starts at 0.

    Returns
    -------
    float
        Largest two standard errors of the m/z in ppm, infinite or ``NaN`` if the points do not determine the curve.
    """
    degree = curve.degree()
    tof_range = np.linspace(0, tof_last, CALIBRATION_RANGE_POINTS)
    _, singular_values, components = np.linalg.svd(np.vander(2 * tof / tof_last - 1, degree + 1), full_matrices=False)
    projected = np.vander(2 * tof_range / tof_last - 1, degree + 1) @ components.T
    residual_variance = ((root_mz - curve(tof)) ** 2).sum() / (len(tof) - degree - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        root_errors = np.sqrt(residual_variance * ((projected / singular_values) ** 2).sum(axis=1))
    return float((4e6 * root_errors / np.abs(curve(tof_range))).max())


def fit_calibration(
    folder: Path, metadata: dict[str, str], frames: pd.DataFrame, precursors: pd.DataFrame
) -> np.ndarray:
    """Fit the m/z scale of an acquisition to the precursor m/z that the instrument recorded.

    A rough m/z scale, calculated from the acquisition range, is used to find the MS1 peak of each precursor.
    The square root of the recorded m/z is then fitted as a polynomial of the time-of-flight index of these
    peaks, without outliers. All frames use the same curve. The fit includes the two ends of the acquisition
    range, because few precursors are close to them. Bruker otofControl records the range imprecisely, so its
    acquisitions are fitted without the ends and with a polynomial of lower degree. If the recorded m/z differ
    from the calibration stored in the file, the fitted m/z differ from it too.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    metadata, frames : dict[str, str], pandas.DataFrame
        Results of :func:`read_tdf_tables`.
    precursors : pandas.DataFrame
        One window per precursor from :func:`read_tdf_tables`.

    Returns
    -------
    numpy.ndarray
        m/z of each time-of-flight index.

    Raises
    ------
    InputFileError
        If the acquisition has too few precursors, the curve does not describe them, or its uncertainty
        exceeds the fragment mass tolerance anywhere in the acquisition range.
    """
    margin_mz = OTOF_CONTROL_RANGE_MARGIN_MZ if metadata["AcquisitionSoftware"] == "Bruker otofControl" else 0.0
    root_first = math.sqrt(float(metadata["MzAcqRangeLower"]) - margin_mz)
    root_last = math.sqrt(float(metadata["MzAcqRangeUpper"]) + margin_mz)
    tof_last = int(metadata["DigitizerNumSamples"]) + 1

    rough_root = Polynomial([root_first, (root_last - root_first) / tof_last])
    parent_frames = np.unique(precursors["Parent"].dropna())
    sampled = precursors["Parent"].isin(parent_frames[:: len(parent_frames) // CALIBRATION_FRAMES_MAX + 1])
    peaks = []
    for precursor, tof, intensity in read_parent_peaks(folder, frames, precursors[sampled]):
        near_selected = np.abs(rough_root(tof) ** 2 - precursor.LargestPeakMz) < CALIBRATION_WINDOW_MZ
        if near_selected.any():
            first_tof = tof[near_selected].min()
            summed = np.bincount(tof[near_selected] - first_tof, weights=intensity[near_selected])
            apex = np.convolve(summed, np.ones(3), mode="same").argmax()
            peak = np.arange(
                max(apex - CENTROID_WINDOW_TOF // 2, 0), min(apex + CENTROID_WINDOW_TOF // 2 + 1, len(summed))
            )
            peaks.append((first_tof + np.average(peak, weights=summed[peak]), precursor.LargestPeakMz))
    if len(peaks) < CALIBRATION_PRECURSORS_MIN:
        raise InputFileError(
            f"{folder.name}: {len(peaks)} precursors have an MS1 peak at their recorded m/z, but at least "
            f"{CALIBRATION_PRECURSORS_MIN} are needed to calibrate m/z. {CALIBRATION_ADVICE}"
        )
    peak_tof, recorded_mz = np.array(peaks).T

    range_ends, degree = (([], []), 2) if margin_mz else (([0, tof_last], [root_first, root_last]), 3)
    close = np.ones(len(peak_tof), dtype=bool)
    for _ in range(CALIBRATION_ITERATIONS_MAX):
        fitted = close
        points = np.append(peak_tof[fitted], range_ends[0]), np.append(np.sqrt(recorded_mz[fitted]), range_ends[1])
        curve = Polynomial.fit(*points, degree)
        error_ppm = np.abs(curve(peak_tof) ** 2 / recorded_mz - 1) * 1e6
        error_ppm_median = float(np.median(error_ppm))
        close = error_ppm < 3 * max(1.4826 * error_ppm_median, 1.5)
        if (close == fitted).all():
            break
    uncertainty_ppm = calibration_uncertainty_ppm(curve, *points, tof_last)
    if (
        error_ppm_median > CALIBRATION_ERROR_PPM_MAX
        or len(np.unique(peak_tof[fitted])) < CALIBRATION_PRECURSORS_MIN
        or not uncertainty_ppm <= FRAGMENT_MASS_TOL_PPM
    ):
        raise InputFileError(
            f"{folder.name}: m/z cannot be calibrated from the recorded precursors. {fitted.sum()} of {len(peaks)} lie "
            f"close to one curve, with a median error of {error_ppm_median:.0f} ppm, and m/z would be uncertain by up "
            f"to {uncertainty_ppm:.0f} ppm. {CALIBRATION_ADVICE}"
        )
    logger.info(
        "{}: calibrated m/z on {} recorded precursors with a median error of {:.1f} ppm.",
        folder.name,
        fitted.sum(),
        error_ppm_median,
    )
    return curve(np.arange(tof_last)) ** 2


def read_library_mz(folder: Path, metadata: dict[str, str], frames: pd.DataFrame) -> np.ndarray:
    """Read the m/z scale of an acquisition with Bruker's library, as packaged by alpharaw.

    All frames use the calibration of the first frame, as in alphatims. The library and torch share one OpenMP
    thread count. alpharaw raises it when it opens the folder, so it is set back to torch's value.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.
    metadata, frames : dict[str, str], pandas.DataFrame
        Results of :func:`read_tdf_tables`.

    Returns
    -------
    numpy.ndarray
        m/z of each time-of-flight index.

    Raises
    ------
    InputFileError
        If the library cannot read the calibration.
    """
    thread_count = torch.get_num_threads()
    tof = np.arange(int(metadata["DigitizerNumSamples"]) + 1, dtype=np.float64)
    mz = np.empty_like(tof)
    tof_pointer, mz_pointer = (values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for values in (tof, mz))
    with open_bruker_d_folder(str(folder)) as (library, handle):
        library.tims_set_num_threads(thread_count)
        if not handle or not library.tims_index_to_mz(handle, int(frames.index[0]), tof_pointer, mz_pointer, len(tof)):
            message = ctypes.create_string_buffer(1024)
            library.tims_get_last_error_string(message, len(message))
            raise InputFileError(f"Bruker's library cannot read {folder}: {message.value.decode()}")
    return mz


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
    (2.0, 500.0)
    """
    near_selected = np.abs(mz - selected_mz) < 2 * ISOTOPE_MZ_TOLERANCE
    if not near_selected.any():
        return np.nan, np.nan
    center = np.average(mz[near_selected], weights=intensity[near_selected])
    on_grid = np.abs(mz[:, None] - center - ISOTOPE_GRID * MASS_ISOTOPE) < ISOTOPE_MZ_TOLERANCE
    observed = intensity.astype(np.float64) @ on_grid

    monoisotopic_mz = selected_mz - ISOTOPES_BELOW * MASS_ISOTOPE / CHARGES
    heavy_isotopes_mean = AVERAGINE_HEAVY_ISOTOPES_PER_DA * CHARGES * (monoisotopic_mz - MASS_PROTON)
    expected = ISOTOPE_WEIGHTS * heavy_isotopes_mean[:, None] ** ISOTOPES
    similarity = expected @ observed / np.linalg.norm(expected, axis=1)
    best = similarity.argmax()
    lead = similarity[best] - similarity[CHARGES[best] != CHARGES].max()
    if lead < ISOTOPE_SCORE_MARGIN_MIN * np.linalg.norm(observed) or np.count_nonzero(observed * expected[best]) < 2:
        return np.nan, np.nan
    return float(CHARGES[best]), float(monoisotopic_mz[best])


class BrukerParser(BaseSpectrumConverter):
    """Read ddaPASEF acquisitions of Bruker timsTOF instruments.

    alpharaw decodes the frames and alphatims centroids them. Bruker's library calculates the m/z. It exists only
    for Windows and Linux on x86-64 processors, so other computers use :func:`fit_calibration`. The folders contain
    no peptide labels, so the spectra are unlabeled in both conversion modes.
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
        m/z gets both from its MS1 isotope pattern. Where the pattern is unclear, charge stays ``NaN`` and
        ``precursor_mz_observed`` is the selected peak.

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
            If the folder contains no timsTOF data that can be read, or its m/z cannot be calibrated.
        """
        logger.info(f"Reading {file_path.name}...")
        metadata, frames, windows = read_tdf_tables(file_path)

        selected = windows.drop_duplicates("Precursor")
        mz_values = (
            read_library_mz(file_path, metadata, frames)
            if BRUKER_LIBRARY_AVAILABLE
            else fit_calibration(file_path, metadata, frames, selected)
        )
        fragment_tof, fragment_intensity, fragment_starts = read_spectra(file_path, frames, windows)
        has_peaks = np.diff(fragment_starts) > 0
        precursors = selected[has_peaks]
        if len(precursors) < len(selected):
            logger.warning(f"{file_path.name}: skipped {len(selected) - len(precursors)} MS2 spectra without peaks.")
        without_charge = precursors["Charge"].isna()
        imputed = {
            precursor.Index: isotope_charge(mz_values[tof], intensity, precursor.LargestPeakMz)
            for precursor, tof, intensity in read_parent_peaks(file_path, frames, precursors[without_charge])
        }
        precursors = precursors.fillna(
            pd.DataFrame.from_dict(imputed, orient="index", columns=["Charge", "MonoisotopicMz"], dtype=float)
        )

        target_column, lower_offset_column, upper_offset_column = ISOLATION_WINDOW_COLUMNS
        precursor_df = pd.DataFrame(
            {
                "precursor_mz_observed": precursors["MonoisotopicMz"].fillna(precursors["LargestPeakMz"]),
                "charge": precursors["Charge"].astype(np.float64),
                "rt": frames.loc[precursors["Frame"], "Time"].to_numpy() / 60,
                "spec_idx": precursors["Precursor"],
                "ms_level": MS_LEVEL_FRAGMENT,
                target_column: precursors["IsolationMz"],
                lower_offset_column: precursors["IsolationWidth"] / 2,
                upper_offset_column: precursors["IsolationWidth"] / 2,
                "source_file": file_path.name,
                "flat_frag_start_idx": fragment_starts[:-1][has_peaks],
                "flat_frag_stop_idx": fragment_starts[1:][has_peaks],
                **cls.label_columns(None),
            }
        ).reset_index(drop=True)
        fragment_df = pd.DataFrame({"mz": mz_values[fragment_tof], "intensity": fragment_intensity})
        logger.info(
            "{}: {} MS2 spectra, {} without a recorded charge. The MS1 isotope pattern gave the charge for {} of them.",
            file_path.name,
            len(precursor_df),
            int(without_charge.sum()),
            int(precursors.loc[without_charge, "Charge"].notna().sum()),
        )
        cls.save_tables(precursor_df, fragment_df, output_folder / f"{file_path.stem}.hdf")
        return len(precursor_df)


def main() -> None:
    """Convert Bruker timsTOF folders to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("Bruker timsTOF", "*.d", BrukerParser)
    app()


if __name__ == "__main__":
    main()
