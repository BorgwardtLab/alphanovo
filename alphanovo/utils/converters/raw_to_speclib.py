"""Read Thermo raw files into HDF spectral libraries through alpharaw."""

import warnings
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
# Bounds within which ProteoWizard and ThermoRawFileParser accept the monoisotopic m/z of the scan trailer
# as the selected ion: these distances from the isolation target for isolation half-widths up to
# NARROW_ISOLATION_HALF_WIDTH_MAX, the isolation window itself for wider ones.
NARROW_ISOLATION_HALF_WIDTH_MAX = 2.0
MONOISOTOPIC_MZ_BELOW_TARGET_MAX = 3.0
MONOISOTOPIC_MZ_ABOVE_TARGET_MAX = 2.5
UNCENTROIDED_SCAN_WARNING = "Profile scan .* cannot be centroided"
SCAN_EVENT_DEPENDENT = "On"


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


def fragment_spectrum_tables(
    spectrum_df: pd.DataFrame, peak_df: pd.DataFrame, isolation_width_offsets: np.ndarray, source_file: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the MS2 spectra of an alpharaw acquisition as spectral-library tables.

    The precursor fields follow the mzML that ProteoWizard and ThermoRawFileParser write for the same file.

    Parameters
    ----------
    spectrum_df : pandas.DataFrame
        alpharaw spectrum table of all scans, with ``precursor_mz`` and ``precursor_charge``
        read from the scan trailer.
    peak_df : pandas.DataFrame
        alpharaw peak table with ``mz`` and ``intensity``.
    isolation_width_offsets : numpy.ndarray
        Offset of the isolation window centre from the isolation target, one per MS2 spectrum.
    source_file : str
        File name stored with every spectrum.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Precursor table and fragment table of the MS2 spectra. ``spec_idx`` is the scan
        number. ``precursor_mz_observed`` is the monoisotopic m/z of the scan trailer, or the isolation
        target when the instrument recorded none or recorded one outside the accepted bounds around the
        target. A charge of 0 becomes ``NaN``. The isolation window is the target m/z with half the
        isolation width on either side, shifted by the isolation offset.

    Raises
    ------
    ValueError
        If the acquisition has no MS2 spectra or an MS2 spectrum has no peaks.

    Example
    -------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from alphanovo.utils.converters.raw_to_speclib import fragment_spectrum_tables
    >>> spectrum_df = pd.DataFrame(
    ...     {
    ...         "spec_idx": [0, 1],
    ...         "peak_start_idx": [0, 2],
    ...         "peak_stop_idx": [2, 3],
    ...         "rt": [0.1, 0.2],
    ...         "precursor_mz": [-1.0, 500.25],
    ...         "precursor_charge": [0, 2],
    ...         "isolation_lower_mz": [-1.0, 499.5],
    ...         "isolation_upper_mz": [-1.0, 501.5],
    ...         "ms_level": [1, 2],
    ...     }
    ... )
    >>> peak_df = pd.DataFrame({"mz": [100.0, 200.0, 300.0], "intensity": [1.0, 2.0, 3.0]})
    >>> precursors, fragments = fragment_spectrum_tables(spectrum_df, peak_df, np.zeros(1), "run.raw")
    >>> precursors[["spec_idx", "charge", "isolation_window_target_mz", "flat_frag_stop_idx"]].values.tolist()
    [[2.0, 2.0, 500.5, 1.0]]
    >>> fragments["mz"].tolist()
    [300.0]
    """
    spectra = spectrum_df[spectrum_df["ms_level"] == MS_LEVEL_FRAGMENT]
    if spectra.empty:
        raise ValueError(f"{source_file} contains no MS2 spectra.")
    peak_starts = spectra["peak_start_idx"].to_numpy()
    peak_counts = spectra["peak_stop_idx"].to_numpy() - peak_starts
    scan_numbers = spectra["spec_idx"].to_numpy() + 1
    if not peak_counts.all():
        raise ValueError(f"MS2 scans without peaks in {source_file}: {scan_numbers[peak_counts == 0].tolist()}")

    fragment_stops = np.cumsum(peak_counts)
    fragment_starts = fragment_stops - peak_counts
    peak_indices = np.repeat(peak_starts - fragment_starts, peak_counts) + np.arange(fragment_stops[-1])
    fragment_df = pd.DataFrame(
        {
            "mz": peak_df["mz"].to_numpy()[peak_indices].astype(np.float64),
            "intensity": peak_df["intensity"].to_numpy()[peak_indices].astype(np.float64),
        }
    )

    isolation_lower_mz = spectra["isolation_lower_mz"].to_numpy()
    isolation_upper_mz = spectra["isolation_upper_mz"].to_numpy()
    isolation_half_width = (isolation_upper_mz - isolation_lower_mz) / 2
    isolation_target_mz = (isolation_lower_mz + isolation_upper_mz) / 2
    narrow_isolation = isolation_half_width <= NARROW_ISOLATION_HALF_WIDTH_MAX
    precursor_mz = spectra["precursor_mz"].to_numpy()
    monoisotopic_mz_rejected = (
        precursor_mz
        < isolation_target_mz - np.where(narrow_isolation, MONOISOTOPIC_MZ_BELOW_TARGET_MAX, isolation_half_width)
    ) | (
        precursor_mz
        > isolation_target_mz + np.where(narrow_isolation, MONOISOTOPIC_MZ_ABOVE_TARGET_MAX, isolation_half_width)
    )
    charge = spectra["precursor_charge"].to_numpy().astype(np.float64)
    charge[charge == 0] = np.nan
    target_column, lower_offset_column, upper_offset_column = ISOLATION_WINDOW_COLUMNS
    precursor_df = pd.DataFrame(
        {
            "precursor_mz_observed": np.where(monoisotopic_mz_rejected, isolation_target_mz, precursor_mz),
            "charge": charge,
            "rt": spectra["rt"].to_numpy(),
            "spec_idx": scan_numbers,
            "ms_level": MS_LEVEL_FRAGMENT,
            target_column: isolation_target_mz,
            lower_offset_column: isolation_half_width - isolation_width_offsets,
            upper_offset_column: isolation_half_width + isolation_width_offsets,
            "source_file": source_file,
            "flat_frag_start_idx": fragment_starts,
            "flat_frag_stop_idx": fragment_stops,
            **BaseSpectrumConverter.label_columns(None),
        }
    )
    return precursor_df, fragment_df


class ThermoRawParser(BaseSpectrumConverter):
    """Read Thermo raw files with Thermo's RawFileReader on the .NET runtime, without Mono.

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

        Parameters
        ----------
        file_path : Path
            Path to the Thermo raw file.
        output_folder : Path
            The folder to save the output file.
        mode : ConversionMode, optional
            Accepted for the shared converter interface.

        Returns
        -------
        int
            Number of MS2 spectra.

        Raises
        ------
        AcquisitionNotDataDependent
            If the file holds MS2 scans that are not data-dependent, as in DIA.
        UserWarning
            If a profile scan has no centroids, which alpharaw would return as profile points.
        """
        ensure_dotnet_runtime()
        # alpharaw fixes its .NET backend when imported, so the runtime has to be in place first.
        from alpharaw.raw_access.pythermorawfilereader import RawFileReader  # noqa: PLC0415
        from alpharaw.thermo import ThermoRawData  # noqa: PLC0415

        logger.info(f"Reading {file_path.name}...")
        raw_file = RawFileReader(str(file_path))
        scan_events = []
        for scan_number in range(raw_file.FirstSpectrumNumber, raw_file.LastSpectrumNumber + 1):
            if raw_file.GetMSOrderForScanNum(scan_number) != MS_LEVEL_FRAGMENT:
                continue
            scan_event = raw_file.GetScanEventForScanNum(scan_number)
            scan_events.append(
                {
                    "scan_number": scan_number,
                    "data_dependent": str(scan_event.Dependent) == SCAN_EVENT_DEPENDENT,
                    "isolation_width_offset": scan_event.GetReaction(0).IsolationWidthOffset,
                }
            )
        raw_file.Close()
        scan_events = pd.DataFrame(scan_events, columns=["scan_number", "data_dependent", "isolation_width_offset"])
        require_data_dependent(scan_events["data_dependent"].astype(bool), file_path.name)

        # One process: alpharaw's process pool stalled on a 3 GB DIA acquisition, and one process reads it in seconds.
        raw_data = ThermoRawData(centroided=True, dda=True, process_count=1)
        with warnings.catch_warnings():
            # alpharaw returns the profile points of a scan it cannot centroid, which are not peaks.
            warnings.filterwarnings("error", message=UNCENTROIDED_SCAN_WARNING)
            raw_data.import_raw(str(file_path))
        spectrum_df = raw_data.spectrum_df
        scan_numbers = spectrum_df.loc[spectrum_df["ms_level"] == MS_LEVEL_FRAGMENT, "spec_idx"].to_numpy() + 1
        isolation_width_offsets = (
            scan_events.set_index("scan_number")["isolation_width_offset"].loc[scan_numbers].to_numpy()
        )
        precursor_df, fragment_df = fragment_spectrum_tables(
            spectrum_df, raw_data.peak_df, isolation_width_offsets, file_path.name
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
