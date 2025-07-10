"""
Module for converting MGF files to HDF spectral library format.

This module provides functionality to parse MGF (Mascot Generic Format) files
and convert them into HDF spectral library format. It handles peptide modifications,
spectrum parsing, and chunked processing of large files.
"""

from __future__ import annotations

import re
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from pyteomics import mgf
from tqdm import tqdm

from alphanovo.utils.data import distribute_function, make_chunks

warnings.filterwarnings("ignore")


@dataclass
class Modification:
    """
    Class representing a peptide modification with its properties.

    Parameters
    ----------
    residue : str, optional
        The amino acid residue that is modified
    mass_shift : float
        The mass shift caused by the modification
    name : str
        The name of the modification
    position : int, optional
        The position of the modification in the peptide sequence
    """

    residue: str | None
    mass_shift: float
    name: str
    position: int | None = None


class ModificationConfig:
    """
    Configuration class for allowed modifications.

    Attributes
    ----------
    MASS_TOLERANCE : float
        Mass tolerance in Daltons for matching modifications
    ALLOWED_MODIFICATIONS : tuple of Modification
        List of allowed modifications with their properties
    """

    MASS_TOLERANCE = 0.01  # Mass tolerance in Daltons

    ALLOWED_MODIFICATIONS = (
        Modification(residue="M", mass_shift=15.995, name="Oxidation@M"),
        Modification(residue="N", mass_shift=0.984, name="Deamidated@N"),
        Modification(residue="Q", mass_shift=0.984, name="Deamidated@Q"),
        Modification(residue="C", mass_shift=57.021, name="Carbamidomethyl@C"),
        Modification(residue="S", mass_shift=79.966, name="Phospho@S"),
        Modification(residue="T", mass_shift=79.966, name="Phospho@T"),
        Modification(residue="Y", mass_shift=79.966, name="Phospho@Y"),
        Modification(
            residue=None,
            mass_shift=42.011,
            name="Acetyl@Any_N-term",
            position=0,
        ),
        Modification(
            residue=None,
            mass_shift=43.006,
            name="Carbamyl@Any_N-term",
            position=0,
        ),
        Modification(
            residue=None,
            mass_shift=-17.027,
            name="Gln->pyro-Glu@Q^Any_N-term",
            position=0,
        ),
    )


class ModificationParser:
    """Class for parsing and validating peptide modifications."""

    @staticmethod
    def get_modification_name(residue: str | None, mass_shift: float, position: int) -> str | None:
        """
        Get the modification name based on the residue, mass shift, and position.

        Parameters
        ----------
        residue : str
            The amino acid residue
        mass_shift : float
            The mass shift value
        position : int
            Position in the sequence

        Returns
        -------
        str or None
            The modification name if found in ALLOWED_MODIFICATIONS, else None
        """
        for mod in ModificationConfig.ALLOWED_MODIFICATIONS:
            if (
                abs(mass_shift - mod.mass_shift) <= ModificationConfig.MASS_TOLERANCE
                and (mod.residue is None or residue == mod.residue)
                and (mod.position is None or position == mod.position)
            ):
                return mod.name
        return None

    @staticmethod
    def parse_modifications(
        sequence: str,
    ) -> tuple[str, list[str], list[int], int]:
        """
        Parse the sequence to extract the unmodified sequence and modifications.

        Parameters
        ----------
        sequence : str
            The peptide sequence with modifications

        Returns
        -------
        tuple
            Contains:
            - str: Unmodified amino acid sequence
            - list of str: List of modification names
            - list of int: List of modification positions
            - int: Total number of amino acids

        Raises
        ------
        ValueError
            If sequence format is invalid or modification is unknown
        """
        mods = []
        mod_sites = []
        sequence = sequence.strip()

        # Handle N-terminal modifications that appear before the sequence
        nterm_pattern = re.compile(r"^([+-]?[0-9]*\.?[0-9]+)")

        max_expected_nterm_mods = 3
        for _ in range(max_expected_nterm_mods):
            nterm_match = nterm_pattern.match(sequence)
            if nterm_match:
                mass_shift = float(nterm_match.group(1))
                sequence = sequence[nterm_match.end() :]
                # The first position is 0 for N-terminal modifications
                mod_name = ModificationParser.get_modification_name(None, mass_shift, 0)
                if mod_name:
                    mods.append(mod_name)
                    mod_sites.append(0)
                else:
                    # Unknown modification; raise an error
                    raise ValueError(f"Unknown N-terminal modification with mass shift {mass_shift}")
            else:
                break  # No more N-terminal modifications

        aa_sequence = ""
        position = 1

        # Handle residue modifications
        pattern = re.compile(r"([A-Z])(?:\+([-]?[0-9]*\.?[0-9]+))?")

        idx = 0
        while idx < len(sequence):
            match = pattern.match(sequence, idx)
            if not match:
                raise ValueError(f"Invalid sequence format at position {position}: {sequence[idx:]}")

            residue = match.group(1)
            mod_mass_str = match.group(2)
            aa_sequence += residue

            if mod_mass_str:
                mass_shift = float(mod_mass_str)
                mod_name = ModificationParser.get_modification_name(residue, mass_shift, position)
                if not mod_name:
                    raise ValueError(f"Unknown modification at position {position} with mass shift {mass_shift}")
                mods.append(mod_name)
                mod_sites.append(position)

            position += 1
            idx = match.end()

        return aa_sequence, mods, mod_sites, position - 1


class MGFParser:
    """
    Class for parsing MGF files and creating dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = (
        "charge",
        "precursor_mz",
        "rt",
        "nAA",
    )

    @staticmethod
    def _extract_charge(params: dict) -> int:
        """
        Extract charge from spectrum params.

        Parameters
        ----------
        params : dict
            Dictionary containing spectrum parameters

        Returns
        -------
        int
            The charge state
        """
        return int(re.sub(r"\D", "", str(params["charge"])))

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
            The retention time
        """
        return float(params.get("rtinseconds", params.get("rtinminutes", "0")))

    @staticmethod
    def _validate_fragment_arrays(mz_array: list[float], intensity_array: list[float]) -> None:
        """
        Validate fragment arrays are not empty.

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
            raise ValueError("Fragment m/z or intensity data is missing.")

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
            result = subprocess.run(  # noqa: S602
                f"grep -c 'BEGIN IONS' {mgf_file_path}",
                shell=True,
                capture_output=True,
                text=True,
                check=True,
            )
            return int(result.stdout.strip())
        except subprocess.CalledProcessError:
            # Fallback to Python implementation if grep fails
            count = 0
            with open(mgf_file_path) as f:
                for line in f:
                    if line.strip() == "BEGIN IONS":
                        count += 1
            return count

    @classmethod
    def process_mgf_files(
        cls,
        input_folder: Path,
        output_folder: Path,
        n_jobs: int = 1,
    ) -> None:
        """
        Process multiple MGF files in parallel.

        Parameters
        ----------
        input_folder : Path
            Path to folder containing MGF files
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        """
        mgf_files = list(input_folder.glob("*.mgf"))
        if not mgf_files:
            raise ValueError(f"No MGF files found in {input_folder}")

        logger.info(f"Found {len(mgf_files)} MGF files to process")

        chunks = make_chunks(mgf_files, n=10)
        distribute_function(
            func=cls.process_file_worker,
            X=chunks,
            cls=cls,
            n_jobs=n_jobs,
            description="Processing MGF files",
            total=len(chunks),
            output_folder=output_folder,
        )

    @classmethod
    def process_single_file(cls, mgf_file: Path, output_folder: Path) -> int:
        """
        Process a single MGF file and save the result.

        Parameters
        ----------
        mgf_file : Path
            Path to the MGF file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list = []
        fragment_list = []

        total_spectra = cls.count_spectra(str(mgf_file))
        spectra_iterator = mgf.read(str(mgf_file), use_index=False)

        for spectrum in tqdm(
            spectra_iterator,
            total=total_spectra,
            desc=f"Processing {mgf_file.name}",
        ):
            try:
                params = spectrum.get("params", {})

                charge = cls._extract_charge(params)
                precursor_mz = float(params["pepmass"][0])
                rt = cls._extract_retention_time(params)
                sequence = params.get("seq")

                if sequence:
                    aa_sequence, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)
                else:
                    aa_sequence = ""
                    mods = []
                    mod_sites = []
                    n_aa = 0

                mz_array = spectrum.get("m/z array", [])
                intensity_array = spectrum.get("intensity array", [])
                cls._validate_fragment_arrays(mz_array, intensity_array)

                fragment_start_idx = len(fragment_list)
                fragment_list.extend(
                    [
                        {"mz": mz, "intensity": intensity}
                        for mz, intensity in zip(mz_array, intensity_array, strict=False)
                    ]
                )
                fragment_stop_idx = len(fragment_list)

                precursor_data = {
                    "charge": charge,
                    "precursor_mz": precursor_mz,
                    "rt": rt,
                    "mods": ";".join(mods) if mods else "",
                    "mod_sites": ";".join(map(str, mod_sites)) if mod_sites else "",
                    "sequence": aa_sequence,
                    "nAA": n_aa,
                    "flat_frag_start_idx": fragment_start_idx,
                    "flat_frag_stop_idx": fragment_stop_idx,
                }

                if any(
                    key not in precursor_data or precursor_data[key] is None for key in cls.REQUIRED_PRECURSOR_FIELDS
                ):
                    raise ValueError(f"Missing required value in precursor data: {precursor_data}")  # noqa: TRY301

                precursor_list.append(precursor_data)

            except Exception as e:  # noqa: BLE001 # TODO: check potential performance issues
                warnings.warn(f"Error processing spectrum in {mgf_file.name}: {e!s}")
                continue

        # Save the processed file
        output_filename = mgf_file.stem + ".hdf"
        cls._save_results(
            precursor_list,
            fragment_list,
            output_folder,
            output_filename,
        )
        return len(precursor_list)

    @staticmethod
    def process_file_worker(files: list[Path], output_folder: Path, cls: type[MGFParser]) -> None:
        """Process a batch of MGF files and convert them to HDF format.

        Parameters
        ----------
        files : List[Path]
            List of paths to MGF files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type[MGFParser]
            The MGFParser class
        """
        for mgf_file in files:
            cls.process_single_file(mgf_file, output_folder)

    @staticmethod
    def _save_results(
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
        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(fragment_list)

        speclib = SpecLibFlat()
        speclib.precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_folder / output_filename))

        logger.info(f"\nSaved {output_filename}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")


def main() -> None:
    """Convert MGF files to HDF spectral library format."""

    app = typer.Typer()

    @app.command()
    def convert(
        input_dir: Annotated[
            Path,
            typer.Argument(help="Path to input directory containing MGF files"),
        ],
        output_dir: Annotated[Path, typer.Argument(help="Output directory for HDF files")],
        n_jobs: Annotated[
            int,
            typer.Option(help="Number of parallel jobs to run"),
        ] = 1,
    ) -> None:
        """Convert MGF files to HDF spectral library format with parallel processing."""
        output_dir.mkdir(parents=True, exist_ok=True)

        MGFParser.process_mgf_files(
            input_dir,
            output_dir,
            n_jobs=n_jobs,
        )

    app()


if __name__ == "__main__":
    main()
