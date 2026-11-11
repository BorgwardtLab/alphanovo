"""
Module for converting mzML files to HDF spectral library format.

This module provides functionality to parse mzML files using pyteomics
and convert them into HDF spectral library format. It tracks spectrum indices.
"""

import re
import warnings
from array import array
from pathlib import Path

from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.errors import IsolationWindowInvalid
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.modification_parser import ModificationParser
from alphanovo.utils.window_metadata import validate_isolation_window_values


class MzMLParser(BaseSpectrumConverter):
    """
    Class for parsing mzML files and creating spectral library dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = (
        "charge",
        "precursor_mz",
        "rt",
        "spec_idx",
        "ms_level",
    )

    @staticmethod
    def parse_scan_number(scan_number: str, index: int) -> int:
        """Read the scan number from an mzML spectrum identifier.

        Parameters
        ----------
        scan_number : str
            Spectrum identifier, either digits or a native ID containing ``scan=``.
        index : int
            Value returned when the identifier holds no scan number.

        Returns
        -------
        int
            Scan number, or ``index``.
        """
        if scan_number.isdigit():
            return int(scan_number)

        match = re.search(r"scan=(\d+)", scan_number)
        if match:
            return int(match.group(1))

        return index

    ISOLATION_WINDOW_FIELDS = (
        ("isolation_window_target_mz", "isolation window target m/z"),
        ("isolation_window_lower_offset", "isolation window lower offset"),
        ("isolation_window_upper_offset", "isolation window upper offset"),
    )

    @staticmethod
    def _extract_isolation_window_info(precursor_info: dict, spectrum_index: int) -> dict[str, float]:
        """Extract the per-spectrum isolation window, or ``NaN`` when absent or invalid.

        A missing or malformed window is not fatal in the converter: it is recorded as
        ``NaN`` and warned about, then enforced at the inference scoring chokepoint in
        window mode. ppm-mode inference is unaffected.
        """
        nan_window = dict.fromkeys((column for column, _ in MzMLParser.ISOLATION_WINDOW_FIELDS), float("nan"))
        isolation_window = precursor_info.get("isolationWindow")
        if isolation_window is None:
            logger.warning(f"Spectrum {spectrum_index}: no isolation window in mzML; recording NaN.")
            return nan_window

        window: dict[str, float] = {}
        for column, mzml_field in MzMLParser.ISOLATION_WINDOW_FIELDS:
            if mzml_field not in isolation_window:
                logger.warning(
                    f"Spectrum {spectrum_index}: missing isolation-window field {mzml_field!r}; recording NaN."
                )
                return nan_window
            try:
                window[column] = float(isolation_window[mzml_field])
            except (TypeError, ValueError):
                logger.warning(
                    f"Spectrum {spectrum_index}: invalid isolation-window value for {mzml_field}: "
                    f"{isolation_window[mzml_field]!r}; recording NaN."
                )
                return nan_window

        try:
            validate_isolation_window_values(
                window["isolation_window_target_mz"],
                window["isolation_window_lower_offset"],
                window["isolation_window_upper_offset"],
            )
        except IsolationWindowInvalid as error:
            logger.warning(f"Spectrum {spectrum_index}: {error} Recording NaN.")
            return nan_window
        return window

    @staticmethod
    def extract_precursor_info(spectrum: dict, spectrum_index: int) -> dict:
        """
        Extract precursor information from spectrum.

        Parameters
        ----------
        spectrum : dict
            Spectrum dictionary from pyteomics
        spectrum_index : int
            Index/position of this spectrum in the file

        Returns
        -------
        dict
            Precursor information dictionary

        Raises
        ------
        ValueError
            If a required precursor field is missing or invalid.
        """
        try:
            precursor_info = spectrum["precursorList"]["precursor"]
            if isinstance(precursor_info, list):
                precursor_info = precursor_info[0]

            selected_ion_info = precursor_info["selectedIonList"]["selectedIon"]
            if isinstance(selected_ion_info, list):
                selected_ion_info = selected_ion_info[0]

            sel_ion = selected_ion_info

            precursor_mz = float(sel_ion.get("selected ion m/z") or sel_ion.get("isolation window target m/z"))
            charge = int(sel_ion["charge state"])

            try:
                rt = float(spectrum["scan start time"])
            except KeyError:
                rt = float(spectrum["scanList"]["scan"][0]["scan start time"])

            ms_level = int(spectrum["ms level"])

        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError(f"Missing or invalid precursor field: {e!r}") from e

        isolation_window_data = MzMLParser._extract_isolation_window_info(precursor_info, spectrum_index)

        return {
            "precursor_mz": precursor_mz,
            "charge": charge,
            "rt": rt,
            "spec_idx": MzMLParser.parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index),
            "ms_level": ms_level,
            "scan_id": MzMLParser.parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index),
            **isolation_window_data,
        }

    @classmethod
    def process_single_file(cls, file_path: Path, output_folder: Path) -> int:
        """
        Process a single mzML file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the mzML file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list = []
        fragment_mz = array("d")
        fragment_intensity = array("d")

        logger.info(f"Processing {file_path.name}...")

        with mzml.MzML(str(file_path), use_index=False, iterative=True) as mzml_reader:
            for spectrum_index, spectrum in enumerate(tqdm(mzml_reader, desc=f"Processing {file_path.name}")):
                try:
                    if spectrum.get("ms level", None) != 2:
                        continue

                    precursor_data = cls.extract_precursor_info(spectrum, spectrum_index)

                    precursor_data["source_file"] = file_path.name

                    sequence = spectrum.get("seq")
                    if sequence:
                        try:
                            aa_sequence, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)
                        except ValueError as e:
                            warnings.warn(f"Could not parse sequence for spectrum {spectrum_index}: {e}")
                            aa_sequence, mods, mod_sites, n_aa = "", [], [], 0
                    else:
                        aa_sequence, mods, mod_sites, n_aa = "", [], [], 0

                    mz_array = spectrum.get("m/z array", [])
                    intensity_array = spectrum.get("intensity array", [])
                    cls.validate_spectrum_arrays(mz_array, intensity_array)

                    fragment_start_idx, fragment_stop_idx = cls.create_fragment_data(
                        mz_array, intensity_array, fragment_mz, fragment_intensity
                    )

                    precursor_data.update(
                        {
                            "flat_frag_start_idx": fragment_start_idx,
                            "flat_frag_stop_idx": fragment_stop_idx,
                            "nAA": n_aa,
                            "sequence": aa_sequence,
                            "mods": ";".join(mods) if mods else "",
                            "mod_sites": ";".join(map(str, mod_sites)) if mod_sites else "",
                        }
                    )

                    cls.validate_precursor_data(precursor_data)

                    precursor_list.append(precursor_data)

                except ValueError as e:
                    logger.warning(f"Skipping spectrum {spectrum_index} in {file_path.name}: {e}")
                    continue
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Error processing spectrum {spectrum_index} in {file_path.name}: {e}")
                    continue

        output_filename = file_path.stem + ".hdf"
        cls.save_results(
            precursor_list,
            fragment_mz,
            fragment_intensity,
            output_folder,
            output_filename,
        )
        return len(precursor_list)

    @classmethod
    def process_mzml_files(
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
    ) -> None:
        """
        Process multiple mzML files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        """
        cls.process_files_parallel(
            input_files,
            output_folder,
            n_jobs=n_jobs,
            description="Processing mzML files",
        )


def main() -> None:
    """Convert mzML files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("mzML", "*.mzML", MzMLParser)
    app()


if __name__ == "__main__":
    main()
