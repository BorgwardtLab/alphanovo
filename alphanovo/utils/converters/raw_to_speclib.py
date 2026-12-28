"""Read Thermo raw files into HDF spectral libraries, with the spectra that mzML converters write."""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from alphanovo.errors import AcquisitionNotDataDependent
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.dotnet import ensure_dotnet_runtime
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

MS_LEVEL_FRAGMENT = 2
SCAN_EVENT_DEPENDENT = "On"
# ProteoWizard and ThermoRawFileParser keep the centroids that the instrument flags as reference or exception.
INCLUDE_REFERENCE_AND_EXCEPTION_PEAKS = True
# ProteoWizard and ThermoRawFileParser take the monoisotopic m/z of the scan trailer as the selected ion
# when it differs from the isolation target by more than MONOISOTOPIC_MZ_TARGET_DISTANCE_MIN and lies within
# these distances of the target for isolation half-widths up to NARROW_ISOLATION_HALF_WIDTH_MAX, or within
# the isolation half-width for wider windows. Otherwise the selected ion is the isolation target.
MONOISOTOPIC_MZ_TARGET_DISTANCE_MIN = 1e-4
NARROW_ISOLATION_HALF_WIDTH_MAX = 2.0
MONOISOTOPIC_MZ_BELOW_TARGET_MAX = 3.0
MONOISOTOPIC_MZ_ABOVE_TARGET_MAX = 2.5


def require_data_dependent(data_dependent: pd.Series, source_file: str) -> None:
    """Reject an acquisition with MS2 scans that the instrument did not trigger on a selected precursor.

    AlphaNovo sequences one precursor per spectrum. The MS2 scans of a DIA or targeted
    acquisition fragment everything in a preset window and carry no selected precursor.

    Parameters
    ----------
    data_dependent : pandas.Series
        Whether each MS2 scan is data-dependent, as its scan event records.
    source_file : str
        File name for the error message.

    Raises
    ------
    AcquisitionNotDataDependent
        If any MS2 scan is not data-dependent.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.utils.converters.raw_to_speclib import require_data_dependent
    >>> require_data_dependent(pd.Series([True, True]), "run.raw")
    """
    scan_count_not_dependent = int((~data_dependent).sum())
    if scan_count_not_dependent:
        raise AcquisitionNotDataDependent(
            f"{source_file}: {scan_count_not_dependent} of {len(data_dependent)} MS2 scans are not data-dependent, "
            "as in a DIA or targeted acquisition. AlphaNovo sequences data-dependent (DDA) spectra, each from one "
            "selected precursor, so this file is not read."
        )


def precursor_table(scans: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Derive the precursor columns of a spectral library from the scan metadata of MS2 scans.

    The values are those that ProteoWizard and ThermoRawFileParser write to mzML for the same scans.

    Parameters
    ----------
    scans : pandas.DataFrame
        One row per MS2 scan with ``scan_number``, ``rt`` in minutes, ``monoisotopic_mz`` and ``charge`` of
        the scan trailer (0 when the instrument recorded none), ``isolation_target_mz``, ``isolation_width``,
        ``isolation_width_offset`` and ``peak_count``.
    source_file : str
        File name stored with every spectrum.

    Returns
    -------
    pandas.DataFrame
        Precursor table. ``spec_idx`` is the scan number. ``precursor_mz_observed`` is the monoisotopic m/z
        where the selected-ion rule accepts it and the isolation target elsewhere. A charge of 0 becomes
        ``NaN``. The isolation window is half the isolation width on either side of the target, shifted by
        the isolation offset. Fragment indices follow the scan order.

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo.utils.converters.raw_to_speclib import precursor_table
    >>> scans = pd.DataFrame(
    ...     {
    ...         "scan_number": [2, 3],
    ...         "rt": [0.1, 0.2],
    ...         "monoisotopic_mz": [500.25, 0.0],
    ...         "charge": [2, 0],
    ...         "isolation_target_mz": [500.5, 620.5],
    ...         "isolation_width": [2.0, 1.0],
    ...         "isolation_width_offset": [0.0, 0.0],
    ...         "peak_count": [3, 1],
    ...     }
    ... )
    >>> precursors = precursor_table(scans, "run.raw")
    >>> precursors[["spec_idx", "precursor_mz_observed", "charge", "flat_frag_stop_idx"]].values.tolist()
    [[2.0, 500.25, 2.0, 3.0], [3.0, 620.5, nan, 4.0]]
    """
    monoisotopic_mz = scans["monoisotopic_mz"].to_numpy(dtype=np.float64)
    isolation_target_mz = scans["isolation_target_mz"].to_numpy(dtype=np.float64)
    isolation_half_width = scans["isolation_width"].to_numpy(dtype=np.float64) / 2
    isolation_width_offset = scans["isolation_width_offset"].to_numpy(dtype=np.float64)
    narrow_isolation = isolation_half_width <= NARROW_ISOLATION_HALF_WIDTH_MAX
    monoisotopic_mz_accepted = (
        (monoisotopic_mz > MONOISOTOPIC_MZ_TARGET_DISTANCE_MIN)
        & (np.abs(isolation_target_mz - monoisotopic_mz) > MONOISOTOPIC_MZ_TARGET_DISTANCE_MIN)
        & (
            monoisotopic_mz
            >= isolation_target_mz - np.where(narrow_isolation, MONOISOTOPIC_MZ_BELOW_TARGET_MAX, isolation_half_width)
        )
        & (
            monoisotopic_mz
            <= isolation_target_mz + np.where(narrow_isolation, MONOISOTOPIC_MZ_ABOVE_TARGET_MAX, isolation_half_width)
        )
    )
    charge = scans["charge"].to_numpy(dtype=np.float64)
    charge[charge == 0] = np.nan
    fragment_stops = np.cumsum(scans["peak_count"].to_numpy())
    target_column, lower_offset_column, upper_offset_column = ISOLATION_WINDOW_COLUMNS
    return pd.DataFrame(
        {
            "precursor_mz_observed": np.where(monoisotopic_mz_accepted, monoisotopic_mz, isolation_target_mz),
            "charge": charge,
            "rt": scans["rt"].to_numpy(),
            "spec_idx": scans["scan_number"].to_numpy(),
            "ms_level": MS_LEVEL_FRAGMENT,
            target_column: isolation_target_mz,
            lower_offset_column: isolation_half_width - isolation_width_offset,
            upper_offset_column: isolation_half_width + isolation_width_offset,
            "source_file": source_file,
            "flat_frag_start_idx": fragment_stops - scans["peak_count"].to_numpy(),
            "flat_frag_stop_idx": fragment_stops,
            **BaseSpectrumConverter.label_columns(None),
        }
    )


class ThermoRawParser(BaseSpectrumConverter):
    """Read Thermo raw files with Thermo's RawFileReader on the .NET runtime, without Mono.

    alpharaw supplies RawFileReader and its Python wrapper. The MS2 scans are read here, because
    alpharaw's own import leaves out the exception peaks that mzML converters keep.
    Raw files carry no peptide labels, so both conversion modes give unlabeled spectra.
    """

    @classmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> int:
        """Read the centroided MS2 spectra of one data-dependent raw file and save them as ``<stem>.hdf``.

        Peaks are the instrument's centroids including reference and exception peaks, sorted by m/z,
        or the stored peaks of a scan acquired in centroid mode.

        Parameters
        ----------
        file_path : Path
            Path to the Thermo raw file.
        output_folder : Path
            The folder to save the output file.
        mode : ConversionMode, optional
            Stop at MS2 scans without peaks in the default ``labeled`` mode, or skip them with a
            warning in ``spectra-only`` mode.

        Returns
        -------
        int
            Number of MS2 spectra.

        Raises
        ------
        AcquisitionNotDataDependent
            If the file holds MS2 scans that are not data-dependent, as in DIA.
        ValueError
            If the file has no MS2 scans, an MS2 scan has no peaks in ``labeled`` mode, or
            an MS2 scan is a profile scan without instrument centroids.
        SpectraWithoutPeaks
            If no MS2 scan has peaks in ``spectra-only`` mode.
        """
        ensure_dotnet_runtime()
        # alpharaw fixes its .NET backend when imported, so the runtime has to be in place first,
        # and Thermo's namespace exists only once alpharaw has loaded RawFileReader.
        from alpharaw.raw_access.clr_utils import DotNetArrayToNPArray  # noqa: PLC0415
        from alpharaw.raw_access.pythermorawfilereader import RawFileReader  # noqa: PLC0415
        from ThermoFisher.CommonCore.Data.Business import Scan  # noqa: PLC0415

        logger.info(f"Reading {file_path.name}...")
        raw_file = RawFileReader(str(file_path))
        scans = []
        fragment_mz = []
        fragment_intensity = []
        for scan_number in range(raw_file.FirstSpectrumNumber, raw_file.LastSpectrumNumber + 1):
            if raw_file.GetMSOrderForScanNum(scan_number) != MS_LEVEL_FRAGMENT:
                continue
            scan_event = raw_file.GetScanEventForScanNum(scan_number)
            data_dependent = str(scan_event.Dependent) == SCAN_EVENT_DEPENDENT
            peak_count = 0
            if data_dependent:
                scan_statistics = raw_file.source.GetScanStatsForScanNumber(scan_number)
                if Scan.FromFile(raw_file.source, scan_number).HasCentroidStream:
                    centroids = raw_file.source.GetCentroidStream(scan_number, INCLUDE_REFERENCE_AND_EXCEPTION_PEAKS)
                    mz = DotNetArrayToNPArray(centroids.Masses)
                    intensity = DotNetArrayToNPArray(centroids.Intensities)
                elif scan_statistics.IsCentroidScan:
                    segmented_scan = raw_file.source.GetSegmentedScanFromScanNumber(scan_number, scan_statistics)
                    mz = DotNetArrayToNPArray(segmented_scan.Positions)
                    intensity = DotNetArrayToNPArray(segmented_scan.Intensities)
                else:
                    raise ValueError(f"Profile scan {scan_number} of {file_path} has no instrument centroids.")
                order = np.argsort(mz, kind="stable")
                fragment_mz.append(mz[order])
                fragment_intensity.append(intensity[order])
                peak_count = len(mz)
            reaction = scan_event.GetReaction(0)
            trailer = raw_file.GetTrailerExtraForScanNum(scan_number)
            scans.append(
                {
                    "scan_number": scan_number,
                    "data_dependent": data_dependent,
                    "rt": raw_file.RTFromScanNum(scan_number),
                    "monoisotopic_mz": float(trailer["Monoisotopic M/Z:"]),
                    "charge": int(trailer["Charge State:"]),
                    "isolation_target_mz": reaction.PrecursorMass,
                    "isolation_width": reaction.IsolationWidth,
                    "isolation_width_offset": reaction.IsolationWidthOffset,
                    "peak_count": peak_count,
                }
            )
        raw_file.Close()

        if not scans:
            raise ValueError(f"{file_path} contains no MS2 scans.")
        scans = pd.DataFrame(scans)
        require_data_dependent(scans["data_dependent"], file_path.name)
        without_peaks = scans["peak_count"] == 0
        if mode.preserves_labels and without_peaks.any():
            scans_without_peaks = scans.loc[without_peaks, "scan_number"].tolist()
            raise ValueError(f"MS2 scans without peaks in {file_path}: {scans_without_peaks}")
        cls.check_spectra_without_peaks(file_path.name, int(without_peaks.sum()), int((~without_peaks).sum()))

        precursor_df = precursor_table(scans[~without_peaks], file_path.name)
        fragment_df = pd.DataFrame(
            {"mz": np.concatenate(fragment_mz), "intensity": np.concatenate(fragment_intensity)}, dtype=np.float64
        )
        logger.info(
            "{}: {} MS2 spectra, {} with unknown acquisition charge",
            file_path.name,
            len(precursor_df),
            int(precursor_df["charge"].isna().sum()),
        )
        cls.save_tables(precursor_df, fragment_df, output_folder / f"{file_path.stem}.hdf")
        return len(precursor_df)


def main() -> None:
    """Convert Thermo raw files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("Thermo raw", "*.raw", ThermoRawParser)
    app()


if __name__ == "__main__":
    main()
