"""Read Bruker timsTOF ``.d`` folders into HDF spectral libraries, one spectrum per ddaPASEF precursor."""

import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON
from alpharaw.bruker.read import read_bruker_binary
from alphatims.bruker import centroid_spectra, set_precursor, trim_spectra
from loguru import logger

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
MZ_CALIBRATION_MODEL = 1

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

FRAME_QUERY = "SELECT Id, Time, MsMsType, NumPeaks, NumScans, TimsId, MzCalibration, T1 FROM Frames"
MZ_CALIBRATION_QUERY = "SELECT * FROM MzCalibration WHERE Id = ?"
WINDOW_QUERY = """
    SELECT i.Precursor, i.Frame, i.ScanNumBegin, i.ScanNumEnd, i.IsolationMz, i.IsolationWidth,
           p.MonoisotopicMz, p.LargestPeakMz, p.Charge, p.Parent
    FROM PasefFrameMsMsInfo i JOIN Precursors p ON p.Id = i.Precursor
    ORDER BY i.Precursor, i.Frame
"""


def read_tdf_tables(folder: Path) -> tuple[dict[str, str], pd.DataFrame, pd.DataFrame, pd.Series]:
    """Read the metadata, frames, isolation windows and m/z calibration of a ddaPASEF acquisition.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.

    Returns
    -------
    tuple[dict[str, str], pandas.DataFrame, pandas.DataFrame, pandas.Series]
        Metadata of the acquisition, frames indexed by frame number, one row per precursor and PASEF frame with
        the isolated scan range, ordered by precursor, and the m/z calibration of the first frame.

    Raises
    ------
    InputFileError
        If the folder contains no timsTOF data, data in the format of early acquisition software, or an m/z
        calibration that :func:`mz_scale` does not model.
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
        mz_calibration = pd.read_sql_query(
            MZ_CALIBRATION_QUERY, connection, params=(int(frames["MzCalibration"].iloc[0]),)
        ).iloc[0]
    if mz_calibration["ModelType"] != MZ_CALIBRATION_MODEL or mz_calibration["C3"] or mz_calibration["dC2"]:
        raise InputFileError(
            f"{folder.name} stores an m/z calibration that is not supported (model {mz_calibration['ModelType']:g}, "
            f"C3 {mz_calibration['C3']}, dC2 {mz_calibration['dC2']}). Convert it to mzML with ProteoWizard."
        )
    return metadata, frames, windows, mz_calibration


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


def mz_scale(calibration: pd.Series, frame_t1: float, tof_count: int) -> np.ndarray:
    """Calculate the m/z of each time-of-flight index from the m/z calibration stored in ``analysis.tdf``.

    Calibration model 1 relates the flight time ``t = index * DigitizerTimebase + DigitizerDelay`` to m/z by
    ``t - C0 = sqrt(1e12 * (mz + C4) / C1') + C2 * mz``. ``C1' = C1 * (1 + dC1 * (T1 - frame_t1) / 1e6)``
    corrects for the digitizer temperature of the frame. Bruker does not document the model, which reproduces the
    m/z of Bruker's library. The equation is quadratic in ``sqrt(mz + C4)`` and solved in a form that stays
    accurate when ``C2`` is zero.

    Parameters
    ----------
    calibration : pandas.Series
        Row of the ``MzCalibration`` table of model 1, with ``C3`` and ``dC2`` zero.
    frame_t1 : float
        Digitizer temperature ``T1`` of the frame whose calibration is used.
    tof_count : int
        Number of time-of-flight indices, ``DigitizerNumSamples + 1``.

    Returns
    -------
    numpy.ndarray
        m/z of each time-of-flight index.
    """
    temperature_factor = 1 + calibration["dC1"] * (calibration["T1"] - frame_t1) / 1e6
    root_scale = math.sqrt(1e12 / (calibration["C1"] * temperature_factor))
    flight_time = (
        np.arange(tof_count) * calibration["DigitizerTimebase"]
        + calibration["DigitizerDelay"]
        - calibration["C0"]
        + calibration["C2"] * calibration["C4"]
    )
    root = 2 * flight_time / (root_scale + np.sqrt(root_scale**2 + 4 * calibration["C2"] * flight_time))
    return root**2 - calibration["C4"]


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

    alpharaw decodes the frames and alphatims centroids them. :func:`mz_scale` calculates the m/z from the
    calibration of the first frame for all frames, as alphatims does. The folders contain no peptide labels, so the
    spectra are unlabeled in both conversion modes.
    """

    DATA_FILES = ("analysis.tdf", "analysis.tdf_bin")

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
            If the folder contains no timsTOF data that can be read.
        """
        logger.info(f"Reading {file_path.name}...")
        metadata, frames, windows, mz_calibration = read_tdf_tables(file_path)

        selected = windows.drop_duplicates("Precursor")
        mz_values = mz_scale(mz_calibration, frames["T1"].iloc[0], int(metadata["DigitizerNumSamples"]) + 1)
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
