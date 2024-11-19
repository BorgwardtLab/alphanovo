"""
Module for converting MGF files to HDF spectral library format.

This module provides functionality to parse MGF (Mascot Generic Format) files
and convert them into HDF spectral library format. It handles peptide modifications,
spectrum parsing, and chunked processing of large files.
"""

import re
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from pyteomics import mgf
from tqdm.rich import tqdm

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

    residue: Optional[str]
    mass_shift: float
    name: str
    position: Optional[int] = None


class ModificationConfig:
    """
    Configuration class for allowed modifications.

    Attributes
    ----------
    MASS_TOLERANCE : float
        Mass tolerance in Daltons for matching modifications
    ALLOWED_MODIFICATIONS : list of Modification
        List of allowed modifications with their properties
    """

    MASS_TOLERANCE = 0.01  # Mass tolerance in Daltons

    ALLOWED_MODIFICATIONS = [
        Modification(residue="M", mass_shift=15.995, name="Oxidation@M"),
        Modification(residue="N", mass_shift=0.984, name="Deamidated@N"),
        Modification(residue="Q", mass_shift=0.984, name="Deamidated@Q"),
        Modification(residue="C", mass_shift=57.021, name="Carbamidomethyl@C"),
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
    ]


class ModificationParser:
    """Class for parsing and validating peptide modifications."""

    @staticmethod
    def get_modification_name(
        residue: str, mass_shift: float, position: int
    ) -> Optional[str]:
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
                abs(mass_shift - mod.mass_shift)
                <= ModificationConfig.MASS_TOLERANCE
                and (mod.residue is None or residue == mod.residue)
                and (mod.position is None or position == mod.position)
            ):
                return mod.name
        return None

    @staticmethod
    def parse_modifications(
        sequence: str,
    ) -> Tuple[str, List[str], List[int], int]:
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
        for _ in range(3):
            nterm_match = nterm_pattern.match(sequence)
            if nterm_match:
                mass_shift = float(nterm_match.group(1))
                sequence = sequence[nterm_match.end() :]
                # The first position is 0 for N-terminal modifications
                mod_name = ModificationParser.get_modification_name(
                    None, mass_shift, 0
                )
                if mod_name:
                    mods.append(mod_name)
                    mod_sites.append(0)
                else:
                    # Unknown modification; raise an error
                    raise ValueError(
                        f"Unknown N-terminal modification with mass shift {mass_shift}"
                    )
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
                raise ValueError(
                    f"Invalid sequence format at position {position}: {sequence[idx:]}"
                )

            residue = match.group(1)
            mod_mass_str = match.group(2)
            aa_sequence += residue

            if mod_mass_str:
                mass_shift = float(mod_mass_str)
                mod_name = ModificationParser.get_modification_name(
                    residue, mass_shift, position
                )
                if not mod_name:
                    raise ValueError(
                        f"Unknown modification at position {position} with mass shift {mass_shift}"
                    )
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
    REQUIRED_PRECURSOR_FIELDS : list of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = [
        "charge",
        "precursor_mz",
        "rt",
        "sequence",
        "nAA",
    ]

    @staticmethod
    def _extract_charge(params: Dict) -> int:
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
    def _extract_retention_time(params: Dict) -> float:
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
    def _validate_fragment_arrays(
        mz_array: List[float], intensity_array: List[float]
    ):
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
            result = subprocess.run(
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
            with open(mgf_file_path, "r") as f:
                for line in f:
                    if line.strip() == "BEGIN IONS":
                        count += 1
            return count

    @classmethod
    def construct_dataframes_chunked(
        cls,
        mgf_file_path: str,
        chunk_size: int,
        output_folder: Path,
        base_filename: str,
    ) -> None:
        """
        Construct and save precursor and fragment dataframes from MGF file in chunks.

        Parameters
        ----------
        mgf_file_path : str
            Path to the MGF file
        chunk_size : int
            Number of spectra to process in each chunk
        output_folder : Path
            Output directory for HDF files
        base_filename : str
            Base name for output files
        """
        total_spectra = cls.count_spectra(mgf_file_path)
        print(f"Processing {total_spectra} spectra in chunks of {chunk_size}")

        precursor_list = []
        fragment_list = []
        chunk_counter = 0

        spectra = mgf.read(mgf_file_path, use_index=False)

        for spectrum_idx, spectrum in enumerate(
            tqdm(spectra, total=total_spectra)
        ):
            params = spectrum.get("params", {})

            try:
                charge = cls._extract_charge(params)
                precursor_mz = float(params["pepmass"][0])
                rt = cls._extract_retention_time(params)
                sequence = params.get("seq")

                if not sequence:
                    raise ValueError("Sequence is missing in spectrum.")

                aa_sequence, mods, mod_sites, nAA = (
                    ModificationParser.parse_modifications(sequence)
                )

                mz_array = spectrum.get("m/z array", [])
                intensity_array = spectrum.get("intensity array", [])
                cls._validate_fragment_arrays(mz_array, intensity_array)

                fragment_start_idx = len(fragment_list)
                fragment_list.extend(
                    [
                        {"mz": mz, "intensity": intensity}
                        for mz, intensity in zip(mz_array, intensity_array)
                    ]
                )
                fragment_stop_idx = len(fragment_list)

                precursor_data = {
                    "charge": charge,
                    "precursor_mz": precursor_mz,
                    "rt": rt,
                    "mods": ";".join(mods) if mods else "",
                    "mod_sites": ";".join(map(str, mod_sites))
                    if mod_sites
                    else "",
                    "sequence": aa_sequence,
                    "nAA": nAA,
                    "flat_frag_start_idx": fragment_start_idx,
                    "flat_frag_stop_idx": fragment_stop_idx,
                }

                if any(
                    not precursor_data[key]
                    for key in cls.REQUIRED_PRECURSOR_FIELDS
                ):
                    raise ValueError(
                        f"Missing required value in precursor data: {precursor_data}"
                    )

                precursor_list.append(precursor_data)

                # Save chunk when reaching chunk_size
                if (spectrum_idx + 1) % chunk_size == 0:
                    cls._save_chunk(
                        precursor_list,
                        fragment_list,
                        output_folder,
                        base_filename,
                        chunk_counter,
                    )
                    precursor_list = []
                    fragment_list = []
                    chunk_counter += 1

            except Exception as e:
                warnings.warn(
                    f"Error processing spectrum {spectrum_idx}: {str(e)}"
                )
                continue

        # Save remaining spectra if any
        if precursor_list:
            cls._save_chunk(
                precursor_list,
                fragment_list,
                output_folder,
                base_filename,
                chunk_counter,
            )

    @staticmethod
    def _save_chunk(
        precursor_list: List[Dict],
        fragment_list: List[Dict],
        output_folder: Path,
        base_filename: str,
        chunk_counter: int,
    ) -> None:
        """
        Save a chunk of data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_list : list of dict
            List of fragment data dictionaries
        output_folder : Path
            Output directory path
        base_filename : str
            Base name for output files
        chunk_counter : int
            Current chunk number
        """
        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(fragment_list)

        speclib = SpecLibFlat()
        speclib.precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        chunk_filename = f"{base_filename}_chunk_{chunk_counter}.hdf"
        speclib.save_hdf(output_folder / chunk_filename)

        print(f"\nSaved chunk {chunk_counter}:")
        print(f"Number of precursors: {len(precursor_df)}")
        print(f"Number of fragments: {len(fragment_df)}")


def main():
    """Convert MGF file to HDF spectral library format."""
    import typer
    from typing_extensions import Annotated

    app = typer.Typer()

    @app.command()
    def convert(
        input_mgf: Annotated[
            Path, typer.Argument(help="Path to input MGF file")
        ],
        output_dir: Annotated[
            Path, typer.Argument(help="Output directory for HDF files")
        ],
        output_name: Annotated[
            Optional[str],
            typer.Option(
                help="Output filename (default: derived from input filename)"
            ),
        ] = None,
        chunk_size: Annotated[
            int,
            typer.Option(help="Number of spectra to process in each chunk"),
        ] = 500000,
    ):
        """Convert MGF file to HDF spectral library format with chunked processing."""
        output_dir.mkdir(parents=True, exist_ok=True)
        base_filename = output_name or input_mgf.stem

        MGFParser.construct_dataframes_chunked(
            str(input_mgf), chunk_size, output_dir, base_filename
        )

    app()


if __name__ == "__main__":
    main()
