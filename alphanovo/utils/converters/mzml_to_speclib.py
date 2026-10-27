"""
Module for converting mzML files to HDF spectral library format.

This module provides functionality to parse mzML files using pyteomics
and convert them into HDF spectral library format. It tracks spectrum indices.
"""

import math
import re
from array import array
from pathlib import Path

from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.errors import IsolationWindowInvalid
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_values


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

    ISOLATION_WINDOW_FIELDS = tuple(
        zip(
            ISOLATION_WINDOW_COLUMNS,
            ("isolation window target m/z", "isolation window lower offset", "isolation window upper offset"),
            strict=True,
        )
    )

    @staticmethod
    def _extract_isolation_window_info(precursor_info: dict, spectrum_index: int) -> dict[str, float]:
        """Extract the per-spectrum isolation window, or ``NaN`` when absent or invalid.

        A missing or malformed window is not fatal in the converter: it is recorded as
        ``NaN`` and warned about, then enforced at the inference scoring chokepoint in
        window mode. ppm-mode inference is unaffected.
        """
        nan_window = dict.fromkeys(ISOLATION_WINDOW_COLUMNS, float("nan"))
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
            validate_isolation_window_values(*(window[column] for column in ISOLATION_WINDOW_COLUMNS))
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

        Notes
        -----
        Use the measured selected-ion m/z, or the instrument isolation target
        when the selected-ion measurement is unavailable. Missing acquisition
        charge remains zero; search annotations never supply precursor fields.
        """
        try:
            precursor_info = spectrum["precursorList"]["precursor"]
            if isinstance(precursor_info, list):
                precursor_info = precursor_info[0]

            selected_ion_info = precursor_info.get("selectedIonList", {}).get("selectedIon", {})
            if isinstance(selected_ion_info, list):
                selected_ion_info = selected_ion_info[0]

            sel_ion = selected_ion_info

            measured_mz = sel_ion.get("selected ion m/z")
            precursor_mz = float(measured_mz) if measured_mz is not None else 0.0
            precursor_mz_source = "selected_ion"
            if not math.isfinite(precursor_mz) or precursor_mz <= 0:
                precursor_mz = float(precursor_info["isolationWindow"]["isolation window target m/z"])
                precursor_mz_source = "isolation_target"
            charge_value = sel_ion.get("charge state")
            charge_observed = float(charge_value) if charge_value is not None else 0.0

            try:
                rt = float(spectrum["scan start time"])
            except KeyError:
                rt = float(spectrum["scanList"]["scan"][0]["scan start time"])

            ms_level = int(spectrum["ms level"])

        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError(f"Missing or invalid precursor field: {e!r}") from e

        if not math.isfinite(precursor_mz) or precursor_mz <= 0:
            raise ValueError("acquisition precursor m/z must be finite and positive")
        if not math.isfinite(charge_observed) or charge_observed < 0 or not charge_observed.is_integer():
            raise ValueError("acquisition charge must be a nonnegative integer")
        charge = int(charge_observed)

        isolation_window_data = MzMLParser._extract_isolation_window_info(precursor_info, spectrum_index)

        return {
            "precursor_mz": precursor_mz,
            "precursor_mz_source": precursor_mz_source,
            "charge": charge,
            "rt": rt,
            "spec_idx": MzMLParser.parse_scan_number(spectrum.get("id", f"scan_{spectrum_index}"), spectrum_index),
            "ms_level": ms_level,
            **isolation_window_data,
        }

    @classmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> int:
        """
        Process a single mzML file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the mzML file
        output_folder : Path
            The folder to save the output files
        mode : ConversionMode, optional
            ``spectra-only`` ignores peptide annotations; the default ``labeled`` mode requires valid
            reference chemistry for every spectrum, independently of the model vocabulary.

        Returns
        -------
        int
            Number of processed spectra

        Notes
        -----
        Invalid spectrum data stops conversion before writing the output file in either
        mode. Labeled conversion also stops on missing or invalid peptide labels.
        """
        mode = ConversionMode(mode)
        precursor_list = []
        fragment_mz = array("d")
        fragment_intensity = array("d")

        logger.info(f"Processing {file_path.name}...")

        with mzml.MzML(str(file_path), use_index=False, iterative=True) as mzml_reader:
            for spectrum_index, spectrum in enumerate(tqdm(mzml_reader, desc=f"Processing {file_path.name}")):
                if spectrum.get("ms level", None) != 2:
                    continue
                sequence = spectrum.get("seq")
                spectrum_id = spectrum.get("id", spectrum_index)
                try:
                    label = cls.label_columns(sequence, mode=mode)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid peptide label {sequence!r} in {file_path}, spectrum {spectrum_id!r} "
                        f"(index {spectrum_index}): {error}"
                    ) from error

                try:
                    precursor_data = cls.extract_precursor_info(spectrum, spectrum_index)

                    precursor_data["source_file"] = file_path.name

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
                            **label,
                        }
                    )

                    cls.validate_precursor_data(precursor_data)

                    precursor_list.append(precursor_data)

                except (KeyError, IndexError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid spectrum {spectrum_id!r} (index {spectrum_index}) in {file_path}: {error}"
                    ) from error

        cls.log_conversion_summary(file_path.name, precursor_list)
        logger.info(
            "{}: {} spectra use the instrument isolation target; {} have unknown acquisition charge",
            file_path.name,
            sum(precursor["precursor_mz_source"] == "isolation_target" for precursor in precursor_list),
            sum(precursor["charge"] == 0 for precursor in precursor_list),
        )

        output_filename = file_path.stem + ".hdf"
        cls.save_results(
            precursor_list,
            fragment_mz,
            fragment_intensity,
            output_folder,
            output_filename,
        )
        return len(precursor_list)


def main() -> None:
    """Convert mzML files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("mzML", "*.mzML", MzMLParser)
    app()


if __name__ == "__main__":
    main()
