"""
Base converter module for shared functionality between different spectrum file format converters.

This module provides common functionality for converting various spectrum file formats
(MGF, mzML, etc.) to HDF spectral library format.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated

import h5py
import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.utils.data import distribute_function, make_chunks

warnings.filterwarnings("ignore")


class BaseSpectrumConverter(ABC):
    """
    Abstract base class for spectrum file converters.

    This class contains shared functionality for processing spectrum files
    and converting them to HDF spectral library format.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS: tuple[str, ...] = ()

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
        fragment_list: list[dict],
    ) -> tuple[int, int]:
        """
        Create fragment data entries and return start/stop indices.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values
        fragment_list : list of dict
            List to append fragment data to

        Returns
        -------
        tuple[int, int]
            Start and stop indices for the fragment data
        """
        fragment_start_idx = len(fragment_list)
        fragment_list.extend(
            [{"mz": mz, "intensity": intensity} for mz, intensity in zip(mz_array, intensity_array, strict=False)]
        )
        fragment_stop_idx = len(fragment_list)
        return fragment_start_idx, fragment_stop_idx

    @staticmethod
    def _save_empty_file(output_folder: Path, output_filename: str) -> None:
        """Save an empty spectral library file."""
        logger.info(f"\nNo spectra processed for {output_filename}")
        logger.info("Number of precursors: 0")
        logger.info("Number of fragments: 0")

        output_path = output_folder / output_filename
        try:
            with h5py.File(str(output_path), "w") as f:
                # Create minimal structure expected by SpecLibFlat
                grp = f.create_group("library")
                precursor_grp = grp.create_group("precursor_df")
                fragment_grp = grp.create_group("fragment_df")

                # Create empty datasets with proper types
                precursor_grp.create_dataset("charge", (0,), dtype="i4", maxshape=(None,))
                precursor_grp.create_dataset("precursor_mz", (0,), dtype="f8", maxshape=(None,))
                precursor_grp.create_dataset("rt", (0,), dtype="f8", maxshape=(None,))
                precursor_grp.create_dataset("nAA", (0,), dtype="i4", maxshape=(None,))
                precursor_grp.create_dataset("flat_frag_start_idx", (0,), dtype="i4", maxshape=(None,))
                precursor_grp.create_dataset("flat_frag_stop_idx", (0,), dtype="i4", maxshape=(None,))

                # Create empty string datasets using h5py's variable-length string type
                str_dtype = h5py.string_dtype(encoding="utf-8")
                precursor_grp.create_dataset("sequence", (0,), dtype=str_dtype, maxshape=(None,))
                precursor_grp.create_dataset("mods", (0,), dtype=str_dtype, maxshape=(None,))
                precursor_grp.create_dataset("mod_sites", (0,), dtype=str_dtype, maxshape=(None,))

                # Create empty fragment datasets
                fragment_grp.create_dataset("mz", (0,), dtype="f8", maxshape=(None,))
                fragment_grp.create_dataset("intensity", (0,), dtype="f8", maxshape=(None,))

            logger.info(f"\nSaved empty {output_filename}")
        except ImportError:
            # If h5py is not available, fall back to SpecLibFlat
            logger.warning("h5py not available, falling back to SpecLibFlat for empty file")

            # Create empty dataframes for SpecLibFlat
            precursor_df = pd.DataFrame()
            fragment_df = pd.DataFrame()

            # Ensure mods and mod_sites columns exist
            precursor_df["mods"] = ""
            precursor_df["mod_sites"] = ""

            speclib = SpecLibFlat()
            speclib.precursor_df = precursor_df
            speclib._fragment_df = fragment_df
            speclib._protein_df = pd.DataFrame()

            speclib.save_hdf(str(output_folder / output_filename))
            logger.info(f"\nSaved {output_filename}:")
            logger.info("Number of precursors: 0")
            logger.info("Number of fragments: 0")

    @staticmethod
    def save_results(
        precursor_list: list[dict],
        fragment_list: list[dict],
        output_folder: Path,
        output_filename: str,
    ) -> None:
        """
        Save processed data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_list : list of dict
            List of fragment data dictionaries
        output_folder : Path
            Output directory path
        output_filename : str
            Name for output file
        """
        # Handle empty data case
        if len(precursor_list) == 0:
            BaseSpectrumConverter._save_empty_file(output_folder, output_filename)
            return

        # Normal case - non-empty data
        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(fragment_list)

        # Ensure mods and mod_sites columns exist and are properly formatted
        if "mods" not in precursor_df.columns:
            precursor_df["mods"] = ""
        if "mod_sites" not in precursor_df.columns:
            precursor_df["mod_sites"] = ""

        speclib = SpecLibFlat()
        speclib.precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_folder / output_filename))

        logger.info(f"\nSaved {output_filename}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")

    @staticmethod
    def resolve_file_patterns(file_patterns: list[str]) -> list[Path]:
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

            if pattern_path.exists() and pattern_path.is_file():
                # Direct file path
                all_files.append(pattern_path)
            else:
                # Pattern matching - use the current directory as base
                parent_dir = pattern_path.parent if pattern_path.parent.exists() else Path(".")
                pattern_name = pattern_path.name

                # Find files matching the pattern
                matched_files = list(parent_dir.glob(pattern_name))
                if matched_files:
                    all_files.extend(matched_files)
                else:
                    logger.warning(f"No files found matching pattern: {pattern}")

        if not all_files:
            raise ValueError(f"No files found matching patterns: {file_patterns}")

        # Remove duplicates and ensure all are files
        unique_files = []
        seen = set()
        for file_path in all_files:
            if file_path.is_file() and file_path not in seen:
                unique_files.append(file_path)
                seen.add(file_path)

        return unique_files

    @classmethod
    def process_files_parallel(
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
        description: str = "Processing files",
    ) -> None:
        """
        Process multiple files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        """
        if not input_files:
            raise ValueError("No input files provided")

        logger.info(f"Found {len(input_files)} files to process")

        if n_jobs == 1:
            # Process sequentially
            for file_path in input_files:
                cls.process_single_file(file_path, output_folder)
        else:
            # Process in parallel
            chunks = make_chunks(input_files, n=10)
            distribute_function(
                func=cls.process_file_worker,
                X=chunks,
                cls=cls,
                n_jobs=n_jobs,
                description=description,
                total=len(chunks),
                output_folder=output_folder,
            )

    @staticmethod
    def process_file_worker(files: list[Path], output_folder: Path, cls: type[BaseSpectrumConverter]) -> None:
        """
        Process a batch of files and convert them to HDF format.

        Parameters
        ----------
        files : list[Path]
            List of paths to files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type[BaseSpectrumConverter]
            The converter class
        """
        for file_path in files:
            cls.process_single_file(file_path, output_folder)

    def validate_precursor_data(self, precursor_data: dict) -> None:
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
        if any(key not in precursor_data or precursor_data[key] is None for key in self.REQUIRED_PRECURSOR_FIELDS):
            raise ValueError(f"Missing required value in precursor data: {precursor_data}")

    @classmethod
    @abstractmethod
    def process_single_file(cls, file_path: Path, output_folder: Path) -> int:
        """
        Process a single file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the input file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """

    @staticmethod
    def process_file_patterns(
        file_patterns: list[str],
        output_folder: Path,
        converter_class: type[BaseSpectrumConverter],
        n_jobs: int = 1,
        description: str = "Processing files",
    ) -> None:
        """
        Process files from patterns or explicit file paths.

        Parameters
        ----------
        file_patterns : list[str]
            List of file patterns (like "*.hdf", "*.mgf") or explicit file paths
        output_folder : Path
            Output directory for processed files
        converter_class : type[BaseSpectrumConverter]
            The converter class to use
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        """
        # Resolve patterns to actual files
        files = BaseSpectrumConverter.resolve_file_patterns(file_patterns)

        if len(files) == 1:
            # Process single file
            logger.info(f"Processing single file: {files[0]}")
            converter_class.process_single_file(files[0], output_folder)
        else:
            # Process multiple files
            logger.info(f"Processing {len(files)} files")
            converter_class.process_files_parallel(
                files,
                output_folder,
                n_jobs=n_jobs,
                description=description,
            )

    @staticmethod
    def create_cli_app(
        file_type: str,
        file_extension: str,
        converter_class: type[BaseSpectrumConverter],
    ) -> typer.Typer:
        """
        Create a standardized CLI application for file conversion.

        Parameters
        ----------
        file_type : str
            Human-readable file type name (e.g., "MGF", "mzML")
        file_extension : str
            File extension pattern (e.g., "*.mgf", "*.mzML")
        converter_class : type[BaseSpectrumConverter]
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
        ) -> None:
            """Convert files to HDF spectral library format with parallel processing."""
            output_dir.mkdir(parents=True, exist_ok=True)

            BaseSpectrumConverter.process_file_patterns(
                files,
                output_dir,
                converter_class,
                n_jobs=n_jobs,
                description=f"Processing {file_type} files",
            )

        # Update the docstring with file type specific information
        convert.__doc__ = f"Convert {file_type} files to HDF spectral library format with parallel processing."

        return app
