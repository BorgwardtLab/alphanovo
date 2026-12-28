"""Read Bruker timsTOF ``.d`` folders into HDF spectral libraries, one spectrum per ddaPASEF precursor."""

import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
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
MZ_CALIBRATION_MODEL = 1

FRAME_QUERY = "SELECT Id, Time, MsMsType, NumPeaks, NumScans, TimsId, MzCalibration, T1 FROM Frames"
MZ_CALIBRATION_QUERY = "SELECT * FROM MzCalibration WHERE Id = ?"
WINDOW_QUERY = """
    SELECT Precursor, Frame, ScanNumBegin, ScanNumEnd, IsolationMz, IsolationWidth
    FROM PasefFrameMsMsInfo ORDER BY Precursor, Frame
"""
PRECURSOR_QUERY = "SELECT Id, MonoisotopicMz, LargestPeakMz, Charge FROM Precursors"


@dataclass(frozen=True, slots=True)
class TdfTables:
    """Tables of a ddaPASEF acquisition read from ``analysis.tdf``.

    ``frames`` and ``precursors`` are indexed by their ids. ``windows`` has one row per precursor and PASEF frame,
    with the isolated scan range, ordered by precursor and frame. ``mz_calibration`` is the m/z calibration of
    the first frame.
    """

    metadata: dict[str, str]
    frames: pd.DataFrame
    windows: pd.DataFrame
    precursors: pd.DataFrame
    mz_calibration: pd.Series


def read_tdf_tables(folder: Path) -> TdfTables:
    """Read the metadata, frames, isolation windows, precursors and m/z calibration of a ddaPASEF acquisition.

    Parameters
    ----------
    folder : pathlib.Path
        Bruker ``.d`` folder.

    Returns
    -------
    TdfTables
        The tables of the acquisition.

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
        return TdfTables(
            metadata=metadata,
            frames=frames,
            windows=pd.read_sql_query(WINDOW_QUERY, connection),
            precursors=pd.read_sql_query(PRECURSOR_QUERY, connection, index_col="Id"),
            mz_calibration=read_mz_calibration(connection, int(frames["MzCalibration"].iloc[0]), folder.name),
        )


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
        Frames of :class:`TdfTables`.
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
        Frames and isolation windows of :class:`TdfTables`.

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


def read_mz_calibration(connection: sqlite3.Connection, calibration_id: int, name: str) -> pd.Series:
    """Read an m/z calibration and check that :func:`mz_scale` models it.

    Parameters
    ----------
    connection : sqlite3.Connection
        Open ``analysis.tdf`` database.
    calibration_id : int
        ``Id`` of the row of the ``MzCalibration`` table.
    name : str
        Name of the ``.d`` folder, for error messages.

    Returns
    -------
    pandas.Series
        The row of the ``MzCalibration`` table.

    Raises
    ------
    InputFileError
        If the calibration is not model 1 with ``C3`` and ``dC2`` zero.
    """
    calibration = pd.read_sql_query(MZ_CALIBRATION_QUERY, connection, params=(calibration_id,)).iloc[0]
    if calibration["ModelType"] != MZ_CALIBRATION_MODEL or calibration["C3"] or calibration["dC2"]:
        raise InputFileError(
            f"{name} stores an m/z calibration that is not supported (model {calibration['ModelType']:g}, "
            f"C3 {calibration['C3']}, dC2 {calibration['dC2']}). Convert it to mzML with ProteoWizard."
        )
    return calibration


def mz_scale(calibration: pd.Series, frame_t1: float, tof_count: int) -> np.ndarray:
    """Calculate the m/z of each time-of-flight index from the m/z calibration stored in ``analysis.tdf``.

    Calibration model 1 relates the flight time ``t = index * DigitizerTimebase + DigitizerDelay`` to m/z by
    ``t - C0 = sqrt(1e12 * (mz + C4) / C1') + C2 * mz``. ``C1' = C1 * (1 + dC1 * (T1 - frame_t1) / 1e6)``
    corrects for the digitizer temperature of the frame. The equation is quadratic in ``sqrt(mz + C4)`` and solved
    in a form that stays accurate when ``C2`` is zero.

    Parameters
    ----------
    calibration : pandas.Series
        Row of the ``MzCalibration`` table, as checked by :func:`read_mz_calibration`.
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

        The PASEF frames of a precursor are summed. ``spec_idx`` is the precursor number of the acquisition, and
        ``rt`` and the isolation window are those of its first PASEF frame, with ``rt`` in minutes.
        ``precursor_mz_observed`` is the monoisotopic m/z. A precursor that the instrument recorded without charge
        and monoisotopic m/z keeps charge ``NaN``, and ``precursor_mz_observed`` is the selected peak.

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
        SpectraWithoutPeaks
            If no precursor has a fragment peak.
        """
        logger.info(f"Reading {file_path.name}...")
        tables = read_tdf_tables(file_path)
        frames = tables.frames
        mz_values = mz_scale(
            tables.mz_calibration, frames["T1"].iloc[0], int(tables.metadata["DigitizerNumSamples"]) + 1
        )
        fragment_tof, fragment_intensity, fragment_starts = read_spectra(file_path, frames, tables.windows)

        first_windows = tables.windows.drop_duplicates("Precursor")
        has_peaks = np.diff(fragment_starts) > 0
        cls.check_spectra_without_peaks(file_path.name, int((~has_peaks).sum()), int(has_peaks.sum()))
        first_windows = first_windows[has_peaks]
        precursors = tables.precursors.loc[first_windows["Precursor"]]

        target_column, lower_offset_column, upper_offset_column = ISOLATION_WINDOW_COLUMNS
        precursor_df = pd.DataFrame(
            {
                "precursor_mz_observed": precursors["MonoisotopicMz"].fillna(precursors["LargestPeakMz"]).to_numpy(),
                "charge": precursors["Charge"].to_numpy(dtype=np.float64),
                "rt": frames.loc[first_windows["Frame"], "Time"].to_numpy() / 60,
                "spec_idx": first_windows["Precursor"].to_numpy(),
                "ms_level": MS_LEVEL_FRAGMENT,
                target_column: first_windows["IsolationMz"].to_numpy(),
                lower_offset_column: first_windows["IsolationWidth"].to_numpy() / 2,
                upper_offset_column: first_windows["IsolationWidth"].to_numpy() / 2,
                "source_file": file_path.name,
                "flat_frag_start_idx": fragment_starts[:-1][has_peaks],
                "flat_frag_stop_idx": fragment_starts[1:][has_peaks],
                **cls.label_columns(None),
            }
        )
        fragment_df = pd.DataFrame({"mz": mz_values[fragment_tof], "intensity": fragment_intensity})
        logger.info(
            "{}: {} MS2 spectra, {} without a recorded charge.",
            file_path.name,
            len(precursor_df),
            int(precursor_df["charge"].isna().sum()),
        )
        cls.save_tables(precursor_df, fragment_df, output_folder / f"{file_path.stem}.hdf")
        return len(precursor_df)


def main() -> None:
    """Convert Bruker timsTOF folders to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("Bruker timsTOF", "*.d", BrukerParser)
    app()


if __name__ == "__main__":
    main()
