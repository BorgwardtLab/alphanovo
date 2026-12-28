"""Convert MGF spectra and peptide labels to HDF spectral libraries."""

import math
import re
import subprocess
from array import array
from pathlib import Path

from loguru import logger
from pyteomics import mgf
from tqdm import tqdm

from alphanovo.errors import IsolationWindowInvalid
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_values


class MGFParser(BaseSpectrumConverter):
    """
    Class for parsing MGF files and creating dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz_observed", "rt", "nAA", "spec_idx")
    ISOLATION_WIDTH_FIELD = "isolation_width"

    @staticmethod
    def _parse_scan_number(scan_number: str, index: int) -> int:
        if scan_number.isdigit():
            return int(scan_number)

        match = re.search(r"Index=(\d+)", scan_number)
        if match:
            return int(match.group(1))

        return index

    @staticmethod
    def _extract_charge(charges: list[int] | None, *, file_path: Path, scan_id: int) -> int | float:
        """Select the first charge candidate parsed by Pyteomics.

        MGF can list multiple candidates in ``CHARGE``. mzML can repeat
        ``possible charge state`` (MS:1000633). AlphaBase's ``SpecLibFlat``
        requires one scalar charge per precursor row.

        Parameters
        ----------
        charges : list of int or None
            Charge candidates in the order listed in the MGF.
        file_path : Path
            Input file reported in warnings.
        scan_id : int
            Spectrum identifier reported in warnings.

        Returns
        -------
        int | float
            Magnitude of the first listed charge, or ``NaN`` when absent.
        """
        if charges is None:
            return math.nan

        charge = abs(charges[0])
        if len(charges) > 1:
            logger.warning(
                "{}: spectrum {} lists multiple precursor charges ({}). Using the first charge ({}).",
                file_path,
                scan_id,
                charges,
                charge,
            )
        return charge

    @staticmethod
    def _extract_retention_time(params: dict) -> float:
        """
        Extract retention time from spectrum params.

        Parameters
        ----------
        params : dict
            Dictionary containing spectrum parameters

        Returns
        -------
        float
            The retention time in seconds
        """
        if "rtinseconds" in params:
            return float(params["rtinseconds"])
        if "rtinminutes" in params:
            return float(params["rtinminutes"]) * 60
        return 0.0

    @staticmethod
    def _extract_isolation_window_info(params: dict) -> dict[str, float]:
        """Extract a canonical isolation window from MGF spectrum parameters.

        Parameters
        ----------
        params : dict
            Lowercase per-spectrum parameters produced by Pyteomics.

        Returns
        -------
        dict[str, float]
            Canonical target, lower-offset, and upper-offset values. All three
            values are ``NaN`` when metadata is absent, incomplete, or invalid.
        """
        target_field, lower_field, upper_field = ISOLATION_WINDOW_COLUMNS
        nan_window = dict.fromkeys(ISOLATION_WINDOW_COLUMNS, math.nan)
        has_target = target_field in params
        has_lower = lower_field in params
        has_upper = upper_field in params
        has_width = MGFParser.ISOLATION_WIDTH_FIELD in params

        if not has_target:
            return nan_window
        if has_lower != has_upper:
            return nan_window
        if not has_lower and not has_width:
            return nan_window

        try:
            target_mz = float(params[target_field])
            if has_lower:
                lower_offset = float(params[lower_field])
                upper_offset = float(params[upper_field])
            else:
                width = float(params[MGFParser.ISOLATION_WIDTH_FIELD])
                lower_offset = width / 2
                upper_offset = width / 2
            validate_isolation_window_values(target_mz, lower_offset, upper_offset)
        except (TypeError, ValueError, IsolationWindowInvalid):
            return nan_window

        return {
            target_field: target_mz,
            lower_field: lower_offset,
            upper_field: upper_offset,
        }

    @staticmethod
    def count_spectra(mgf_file_path: str) -> int:
        """
        Count the total number of spectra in an MGF file using a shell command.

        Parameters
        ----------
        mgf_file_path : str
            Path to the MGF file

        Returns
        -------
        int
            Number of spectra in the file
        """
        try:
            result = subprocess.run(  # noqa: S603
                ["grep", "-c", "BEGIN IONS", str(mgf_file_path)],  # noqa: S607
                capture_output=True,
                text=True,
                check=True,
            )
            return int(result.stdout.strip())
        except subprocess.CalledProcessError:
            count = 0
            with open(mgf_file_path) as f:
                for line in f:
                    if line.strip() == "BEGIN IONS":
                        count += 1
            return count

    @classmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
        spec_idx_by_position: bool = False,
    ) -> int:
        """Process a single MGF file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the MGF file
        output_folder : Path
            The folder to save the output files
        mode : ConversionMode, optional
            Preserve valid labels and reject invalid labels in the default
            ``labeled`` mode; discard all labels in ``spectra-only`` mode.
        spec_idx_by_position : bool, optional
            Identify every spectrum by this file and its zero-based position in it:
            ``spec_idx`` is the position, which also counts skipped spectra, and
            ``source_file`` the name of the MGF file.
            By default ``spec_idx`` is the value of ``SCANS``, or of ``TITLE`` in a
            spectrum without ``SCANS``, when that value consists of digits or contains
            ``Index=<digits>``, and the position otherwise. ``source_file`` is by default
            the ``SOURCE_FILE`` of the spectrum, or the name of the MGF file without one.

        Returns
        -------
        int
            Number of processed spectra

        Notes
        -----
        Invalid spectrum data stops conversion before writing the output file. Spectra
        without peaks stop labeled conversion and are skipped with a warning in ``spectra-only``
        mode. Missing peptide labels leave the spectrum unlabeled; invalid supplied
        labels stop labeled conversion before writing the output file.

        Supply acquisition charge in the MGF's ``CHARGE`` field because
        search-engine assignments can differ. Conversion stores ``PEPMASS``
        as ``precursor_mz_observed`` and warns when selecting the first of multiple
        listed charge candidates. An absent ``CHARGE`` remains ``NaN`` in HDF.
        """
        mode = ConversionMode(mode)
        precursor_list = []
        spectrum_count_without_peaks = 0
        fragment_mz = array("d")
        fragment_intensity = array("d")

        total_spectra = cls.count_spectra(str(file_path))
        spectra_iterator = mgf.read(str(file_path), use_index=False)

        for spectrum_index, spectrum in enumerate(
            tqdm(spectra_iterator, total=total_spectra, desc=f"Processing {file_path.name}")
        ):
            if not mode.preserves_labels and cls.has_no_peaks(spectrum):
                spectrum_count_without_peaks += 1
                continue
            params = spectrum.get("params", {})
            scan_value = str(params.get("scans", params.get("title", spectrum_index)))
            if spec_idx_by_position:
                scan_id, source_file = spectrum_index, file_path.name
            else:
                scan_id = cls._parse_scan_number(scan_value, spectrum_index)
                source_file = str(params.get("source_file", file_path.name))
            sequence = params.get("seq")
            label = cls.label_columns(
                sequence, mode=mode, source=str(file_path), spectrum=f"{scan_id} (index {spectrum_index})"
            )

            try:
                isolation_window = cls._extract_isolation_window_info(params)

                charge = cls._extract_charge(params.get("charge"), file_path=file_path, scan_id=scan_id)
                precursor_mz = float(params["pepmass"][0])
                rt = cls._extract_retention_time(params)
                mz_array = spectrum.get("m/z array", [])
                intensity_array = spectrum.get("intensity array", [])
                cls.validate_spectrum_arrays(mz_array, intensity_array)

                fragment_start_idx, fragment_stop_idx = cls.create_fragment_data(
                    mz_array, intensity_array, fragment_mz, fragment_intensity
                )

                precursor_data = {
                    "charge": charge,
                    "precursor_mz_observed": precursor_mz,
                    "rt": rt,
                    **label,
                    "flat_frag_start_idx": fragment_start_idx,
                    "flat_frag_stop_idx": fragment_stop_idx,
                    "spec_idx": scan_id,
                    "source_file": source_file,
                    "spectrum_title": str(params.get("title", scan_value)),
                    **isolation_window,
                }

                cls.validate_precursor_data(precursor_data)

                precursor_list.append(precursor_data)

            except (KeyError, IndexError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid spectrum {scan_id} (index {spectrum_index}) in {file_path}: {error}"
                ) from error

        cls.check_spectra_without_peaks(file_path.name, spectrum_count_without_peaks, len(precursor_list))
        cls.log_conversion_summary(file_path.name, precursor_list)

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
    """Convert MGF files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("MGF", "*.mgf", MGFParser)
    app()


if __name__ == "__main__":
    main()
