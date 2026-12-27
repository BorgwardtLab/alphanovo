"""Shared conversion of spectrum files to HDF spectral libraries."""

import math
from abc import ABC, abstractmethod
from array import array
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import INSTRUMENT_MASS_TOL_DA, MODIFICATION_NAMES
from alphanovo.errors import SpectraWithoutPeaks
from alphanovo.peptides.annotations import modification_metadata, normalize_modification_site
from alphanovo.peptides.parsing import parse_modified_sequence
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.data import distribute_function, make_chunks
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

_MASS_SHIFT_CANDIDATES = tuple(modification_metadata(name) for name in MODIFICATION_NAMES)


class BaseSpectrumConverter(ABC):
    """Abstract base class for converting spectrum files to HDF spectral libraries.

    Default ``labeled`` conversion preserves valid peptide labels and rejects files
    containing invalid annotations. ``spectra-only`` conversion discards all peptide annotations.
    Labels preserve chemistry independently of the model vocabulary.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    DATA_FILES : tuple of str
        Names of the files that hold the data of a folder input, such as a Bruker ``.d`` folder. Empty for
        formats whose input is a single file.
    """

    REQUIRED_PRECURSOR_FIELDS: tuple[str, ...] = ()
    DATA_FILES: tuple[str, ...] = ()

    @classmethod
    def data_files(cls, path: Path) -> list[Path]:
        """Return the files that hold the data of input ``path``: the files of a folder input, or ``path`` itself."""
        if cls.DATA_FILES:
            return [path / name for name in cls.DATA_FILES]
        return [path]

    @classmethod
    def is_input(cls, path: Path) -> bool:
        """Return whether all data files of ``path`` exist."""
        return all(file.is_file() for file in cls.data_files(path))

    @staticmethod
    def validate_spectrum_arrays(mz_array: list[float], intensity_array: list[float]) -> None:
        """
        Validate spectrum arrays are not empty.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values

        Raises
        ------
        ValueError
            If either array is empty
        """
        if len(mz_array) == 0 or len(intensity_array) == 0:
            raise ValueError("Spectrum m/z or intensity data is missing.")

    @staticmethod
    def create_fragment_data(
        mz_array: list[float],
        intensity_array: list[float],
        fragment_mz: array,
        fragment_intensity: array,
    ) -> tuple[int, int]:
        """
        Append fragment m/z and intensity arrays to compact buffers.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values
        fragment_mz : array
            Buffer for m/z values
        fragment_intensity : array
            Buffer for intensity values

        Returns
        -------
        tuple[int, int]
            Start and stop indices for the fragment data
        """
        fragment_start_idx = len(fragment_mz)
        fragment_mz.extend(mz_array)
        fragment_intensity.extend(intensity_array)
        fragment_stop_idx = len(fragment_mz)
        return fragment_start_idx, fragment_stop_idx

    @staticmethod
    def label_columns(
        seq: str | None,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
        source: str | None = None,
        spectrum: str | int | None = None,
    ) -> dict[str, str | int]:
        """
        Convert a spectrum's peptide label into spectral-library label columns.

        Parameters
        ----------
        seq : str | None
            Modified peptide from the spectrum file.
        mode : ConversionMode, optional
            Ignore annotations in ``spectra-only`` mode or preserve valid chemistry
            in the default ``labeled`` mode.
        source : str | None, optional
            Input path included when rejecting a malformed annotation.
        spectrum : str | int | None, optional
            Spectrum identifier included in annotation errors.

        Returns
        -------
        dict[str, str | int]
            ``sequence``, semicolon-separated ``mods`` and ``mod_sites``, and ``nAA``. Modification
            names are alphabase names. Numeric deltas
            resolve to the closest site-compatible ``MODIFICATION_NAMES`` modification
            within ``INSTRUMENT_MASS_TOL_DA``; unmatched deltas retain their supplied text. Spectra-only
            conversion returns empty strings and ``nAA`` 0 without parsing the label.
            Missing labels also produce empty label columns.

        Raises
        ------
        ValueError
            If a supplied label is invalid in labeled mode.
        """
        mode = ConversionMode(mode)
        labels_empty = {"sequence": "", "mods": "", "mod_sites": "", "nAA": 0}
        if not mode.preserves_labels or not seq or not seq.strip():
            return labels_empty
        try:
            sequence, mods, mod_sites, n_aa = parse_modified_sequence(seq)
            for index, (name, site) in enumerate(zip(mods, mod_sites, strict=True)):
                mods[index], mod_sites[index] = _resolve_mass_shift(sequence, name, site)
        except ValueError as error:
            context = f" in {source}" if source is not None else ""
            if spectrum is not None:
                context += f", spectrum {spectrum}"
            raise ValueError(f"Invalid peptide label {seq!r}{context}: {error}") from error
        sites = ";".join(map(str, mod_sites))
        return {
            "sequence": sequence,
            "mods": ";".join(mods),
            "mod_sites": sites,
            "nAA": n_aa,
        }

    @staticmethod
    def log_conversion_summary(file_name: str, precursor_list: list[dict]) -> None:
        """
        Warn once per file about spectra without an isolation window.

        Parameters
        ----------
        file_name : str
            Name of the converted file.
        precursor_list : list of dict
            Precursor data of the converted spectra, including the isolation-window columns.
        """
        spectrum_count_missing_window = sum(
            math.isnan(precursor[ISOLATION_WINDOW_COLUMNS[0]]) for precursor in precursor_list
        )
        if spectrum_count_missing_window:
            logger.warning(
                f"{file_name}: {spectrum_count_missing_window}/{len(precursor_list)} converted spectra "
                "lack a complete valid isolation window. AlphaNovo inference using the affected spectra "
                "must set inference.precursor_match_mode='ppm'; precursor_match_mode='window' will reject them."
            )

    @staticmethod
    def has_no_peaks(spectrum: dict) -> bool:
        """
        Whether a spectrum neither declares nor holds m/z and intensity values.

        Parameters
        ----------
        spectrum : dict
            Spectrum as read by Pyteomics.

        Returns
        -------
        bool
            False also for invalid data: only one empty array, or no values where mzML declares some.
        """
        return (
            spectrum.get("defaultArrayLength", 0) == 0
            and len(spectrum.get("m/z array", [])) == 0
            and len(spectrum.get("intensity array", [])) == 0
        )

    @staticmethod
    def check_spectra_without_peaks(file_name: str, skipped_count: int, kept_count: int) -> None:
        """
        Warn once per file about spectra that conversion left out because they have no peaks.

        Parameters
        ----------
        file_name : str
            Name of the converted file.
        skipped_count : int
            Number of spectra left out.
        kept_count : int
            Number of spectra with peaks.

        Raises
        ------
        SpectraWithoutPeaks
            If spectra were left out and none is kept.
        """
        if skipped_count and not kept_count:
            raise SpectraWithoutPeaks(f"None of the {skipped_count} MS2 spectra of {file_name} has peaks.")
        if skipped_count:
            logger.warning(f"{file_name}: skipped {skipped_count} MS2 spectra without peaks.")

    @staticmethod
    def save_results(
        precursor_list: list[dict],
        fragment_mz: array,
        fragment_intensity: array,
        output_folder: Path,
        output_filename: str,
    ) -> None:
        """
        Save processed data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_mz : array
            Flattened fragment m/z values
        fragment_intensity : array
            Flattened fragment intensity values
        output_folder : Path
            Output directory path
        output_filename : str
            Name for output file
        """
        if len(precursor_list) == 0 or len(fragment_mz) == 0:
            raise ValueError(f"No spectra with peaks to save as {output_filename}.")
        if len(fragment_mz) != len(fragment_intensity):
            raise ValueError("Fragment m/z and intensity buffers have mismatched lengths.")

        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(
            {
                "mz": np.frombuffer(fragment_mz, dtype=np.float64),
                "intensity": np.frombuffer(fragment_intensity, dtype=np.float64),
            }
        )

        BaseSpectrumConverter.save_tables(precursor_df, fragment_df, output_folder / output_filename)

    @staticmethod
    def save_tables(precursor_df: pd.DataFrame, fragment_df: pd.DataFrame, output_path: Path) -> None:
        """
        Save precursor and fragment tables as a spectral library.

        Parameters
        ----------
        precursor_df : pandas.DataFrame
            One row per spectrum, with ``flat_frag_start_idx`` and ``flat_frag_stop_idx`` into ``fragment_df``.
            ``rt_norm`` and empty ``mods`` and ``mod_sites`` columns are added in place when missing.
        fragment_df : pandas.DataFrame
            Flattened ``mz`` and ``intensity`` of all spectra.
        output_path : Path
            Path of the HDF file to write.
        """
        if "mods" not in precursor_df.columns:
            precursor_df["mods"] = ""
        if "mod_sites" not in precursor_df.columns:
            precursor_df["mod_sites"] = ""

        rt_max = precursor_df["rt"].max() if "rt" in precursor_df.columns else 0
        if rt_max > 0:
            precursor_df["rt_norm"] = precursor_df["rt"] / rt_max
        else:
            if "rt" not in precursor_df.columns:
                logger.warning("RT column not found in precursor data. Setting rt_norm to 0.")
            else:
                logger.warning(f"RT max is {rt_max} (expected > 0). Likely missing in the file. Setting rt_norm to 0.")
            precursor_df["rt_norm"] = 0.0

        speclib = SpecLibFlat()
        speclib._precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_path))

        logger.info(f"\nSaved {output_path.name}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")

    @classmethod
    def resolve_file_patterns(cls, file_patterns: list[str]) -> list[Path]:
        """
        Resolve file patterns (like *.hdf, *.mgf) to actual file paths.

        Parameters
        ----------
        file_patterns : list of str
            List of file patterns or explicit file paths

        Returns
        -------
        list[Path]
            List of resolved file paths

        Raises
        ------
        ValueError
            If no files are found matching the patterns
        """
        all_files = []

        for pattern in file_patterns:
            pattern_path = Path(pattern)

            if cls.is_input(pattern_path):
                all_files.append(pattern_path)
            else:
                matched_files = list(pattern_path.parent.glob(pattern_path.name))
                if matched_files:
                    all_files.extend(matched_files)
                else:
                    logger.warning(f"No files found matching pattern: {pattern}")

        if not all_files:
            raise ValueError(f"No files found matching patterns: {file_patterns}")

        return list({f for f in dict.fromkeys(all_files) if cls.is_input(f)})

    @classmethod
    def process_files_parallel(
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> None:
        """Process multiple files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        mode : ConversionMode, optional
            Preserve valid labels and reject invalid labels in the default
            ``labeled`` mode; discard all labels in ``spectra-only`` mode.

        Raises
        ------
        ValueError
            If no input files are provided.
        ExceptionGroup
            If any conversions fail, after all files have finished. Includes the failed
            input paths and each file's original exception.
        """
        if not input_files:
            raise ValueError("No input files provided")

        logger.info(f"Found {len(input_files)} files to process")

        if n_jobs == 1:
            failures = cls.process_file_worker(input_files, output_folder, cls, mode=mode)
        else:
            chunks = make_chunks(input_files, n=10)
            failures_by_chunk = distribute_function(
                func=cls.process_file_worker,
                X=chunks,
                cls=cls,
                n_jobs=n_jobs,
                total=len(chunks),
                output_folder=output_folder,
                mode=mode,
            )
            failures = [failure for chunk_failures in failures_by_chunk for failure in chunk_failures]

        if failures:
            paths_failed = "\n".join(str(file_path) for file_path, _ in failures)
            raise ExceptionGroup(
                f"Failed to convert {len(failures)} file(s):\n{paths_failed}",
                [error for _, error in failures],
            )

    @staticmethod
    def process_file_worker(
        files: list[Path],
        output_folder: Path,
        cls: type["BaseSpectrumConverter"],
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> list[tuple[Path, Exception]]:
        """Process a batch of files and convert them to HDF format.

        Parameters
        ----------
        files : list[Path]
            List of paths to files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type["BaseSpectrumConverter"]
            The converter class
        mode : ConversionMode, optional
            Preserve valid labels and reject invalid labels in the default
            ``labeled`` mode; discard all labels in ``spectra-only`` mode.

        Returns
        -------
        list[tuple[Path, Exception]]
            Failed input paths and their exceptions, collected after attempting every file.
        """
        failures = []
        for file_path in files:
            try:
                cls.process_single_file(file_path, output_folder, mode=mode)
            except Exception as error:  # noqa: BLE001 # Defer failures until all HDF writers finish.
                error.add_note(f"Input file: {file_path}")
                failures.append((file_path, error))
        return failures

    @classmethod
    def validate_precursor_data(cls, precursor_data: dict) -> None:
        """
        Validate that precursor data contains all required fields.

        Parameters
        ----------
        precursor_data : dict
            Dictionary containing precursor data

        Raises
        ------
        ValueError
            If required fields are missing
        """
        missing_fields = [
            key for key in cls.REQUIRED_PRECURSOR_FIELDS if key not in precursor_data or precursor_data[key] is None
        ]
        if missing_fields:
            raise ValueError(f"Missing required fields: {missing_fields} in {precursor_data}")

    @classmethod
    @abstractmethod
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> int:
        """Process a single file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the input file
        output_folder : Path
            The folder to save the output files
        mode : ConversionMode, optional
            Preserve valid labels and reject invalid labels in the default
            ``labeled`` mode; discard all labels in ``spectra-only`` mode.

        Returns
        -------
        int
            Number of processed spectra
        """

    @staticmethod
    def process_file_patterns(
        file_patterns: list[str],
        output_folder: Path,
        converter_class: type["BaseSpectrumConverter"],
        n_jobs: int = 1,
        *,
        mode: ConversionMode = ConversionMode.LABELED,
    ) -> None:
        """Process files from patterns or explicit file paths.

        Parameters
        ----------
        file_patterns : list[str]
            List of file patterns (like "*.hdf", "*.mgf") or explicit file paths
        output_folder : Path
            Output directory for processed files
        converter_class : type["BaseSpectrumConverter"]
            The converter class to use
        n_jobs : int
            Number of parallel jobs to run
        mode : ConversionMode, optional
            Preserve valid labels and reject invalid labels in the default
            ``labeled`` mode; discard all labels in ``spectra-only`` mode.
        """
        files = converter_class.resolve_file_patterns(file_patterns)

        if len(files) == 1:
            logger.info(f"Processing single file: {files[0]}")
            converter_class.process_single_file(files[0], output_folder, mode=mode)
        else:
            logger.info(f"Processing {len(files)} files")
            converter_class.process_files_parallel(
                files,
                output_folder,
                n_jobs=n_jobs,
                mode=mode,
            )

    @staticmethod
    def create_cli_app(
        file_type: str,
        file_extension: str,
        converter_class: type["BaseSpectrumConverter"],
    ) -> typer.Typer:
        """
        Create a standardized CLI application for file conversion.

        Parameters
        ----------
        file_type : str
            Human-readable file type name (e.g., "MGF", "mzML")
        file_extension : str
            File extension pattern (e.g., "*.mgf", "*.mzML")
        converter_class : type["BaseSpectrumConverter"]
            The converter class to use

        Returns
        -------
        typer.Typer
            Configured typer application
        """
        app = typer.Typer()

        @app.command()
        def convert(
            files: Annotated[
                list[str],
                typer.Argument(help="File patterns (like *.hdf, *.mgf) or explicit file paths to convert"),
            ],
            output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output directory for converted files")],
            n_jobs: Annotated[
                int,
                typer.Option("--jobs", "-j", help="Number of parallel jobs to run"),
            ] = 1,
            *,
            mode: Annotated[
                ConversionMode,
                typer.Option("--mode", help="Validate and preserve peptide labels or discard all labels"),
            ] = ConversionMode.LABELED,
        ) -> None:
            """Convert files to HDF spectral library format with parallel processing."""
            output_dir.mkdir(parents=True, exist_ok=True)

            BaseSpectrumConverter.process_file_patterns(
                files,
                output_dir,
                converter_class,
                n_jobs=n_jobs,
                mode=mode,
            )

        convert.__doc__ = f"Convert {file_type} files to HDF spectral library format with parallel processing."

        return app


def _resolve_mass_shift(sequence: str, name: str, site: int) -> tuple[str, int]:
    """Match numeric annotations to the closest supported chemistry at their site."""
    annotation = modification_metadata(name)
    if annotation.kind != "mass_delta":
        return name, site

    annotation_closest = (name, site)
    mass_error_da_min = math.inf
    for candidate in _MASS_SHIFT_CANDIDATES:
        mass_error_da = abs(candidate.mass_shift - annotation.mass_shift)
        if mass_error_da > INSTRUMENT_MASS_TOL_DA or mass_error_da >= mass_error_da_min:
            continue
        try:
            site_candidate = normalize_modification_site(sequence, candidate.name, site)
        except ValueError:
            continue
        annotation_closest = (candidate.name, site_candidate)
        mass_error_da_min = mass_error_da
    return annotation_closest
