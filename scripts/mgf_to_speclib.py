"""Module for converting MGF files to HDF spectral library format."""

import re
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
    """Represents a peptide modification with its properties."""

    residue: Optional[str]
    mass_shift: float
    name: str
    position: Optional[int] = None


class ModificationConfig:
    """Configuration class for allowed modifications."""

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
    """Handles parsing and validation of peptide modifications."""

    @staticmethod
    def get_modification_name(
        residue: str, mass_shift: float, position: int
    ) -> Optional[str]:
        """
        Get the modification name based on the residue, mass shift, and position.

        Args:
            residue: The amino acid residue
            mass_shift: The mass shift value
            position: Position in the sequence

        Returns
        -------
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

        Args:
            sequence: The peptide sequence with modifications

        Returns
        -------
            Tuple containing:
            - Unmodified amino acid sequence
            - List of modification names
            - List of modification positions
            - Total number of amino acids

        Raises
        ------
            ValueError: If sequence format is invalid or modification is unknown
        """
        mods = []
        mod_sites = []

        # Handle N-terminal modifications that appear before the sequence
        nterm_pattern = re.compile(r"^([+-]?[0-9]*\.?[0-9]+)")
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
    """Handles parsing of MGF files and creation of dataframes."""

    REQUIRED_PRECURSOR_FIELDS = [
        "charge",
        "precursor_mz",
        "rt",
        "sequence",
        "nAA",
    ]

    @staticmethod
    def _extract_charge(params: Dict) -> int:
        """Extract charge from spectrum params."""
        return int(re.sub(r"\D", "", str(params["charge"])))

    @staticmethod
    def _extract_retention_time(params: Dict) -> float:
        """Extract retention time from spectrum params."""
        return float(params.get("rtinseconds", params.get("rtinminutes", "0")))

    @staticmethod
    def _validate_fragment_arrays(
        mz_array: List[float], intensity_array: List[float]
    ):
        """Validate fragment arrays are not empty."""
        if len(mz_array) == 0 or len(intensity_array) == 0:
            raise ValueError("Fragment m/z or intensity data is missing.")

    @classmethod
    def construct_dataframes(
        cls, mgf_file_path: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Construct precursor and fragment dataframes from MGF file.

        Args:
            mgf_file_path: Path to the MGF file

        Returns
        -------
            Tuple of (precursor_df, fragment_df)

        Raises
        ------
            RuntimeError: If there's an error processing any spectrum
        """
        precursor_list = []
        fragment_list = []

        spectra = mgf.read(mgf_file_path)

        for spectrum in tqdm(spectra):
            try:
                params = spectrum.get("params", {})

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

                # Validate required fields
                if any(
                    not precursor_data[key]
                    for key in cls.REQUIRED_PRECURSOR_FIELDS
                ):
                    raise ValueError(
                        f"Missing required value in precursor data: {precursor_data}"
                    )

                precursor_list.append(precursor_data)

            except Exception as e:
                raise RuntimeError(f"Error processing spectrum: {e}")

        return pd.DataFrame(precursor_list), pd.DataFrame(fragment_list)


def main():
    """Convert MGF file to HDF spectral library format."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert MGF file to HDF spectral library format."
    )
    parser.add_argument("input_mgf", type=str, help="Path to input MGF file")
    parser.add_argument(
        "output_dir", type=str, help="Output directory for HDF file"
    )
    parser.add_argument(
        "--output_name",
        type=str,
        help="Output filename (default: derived from input filename)",
    )

    args = parser.parse_args()

    mgf_file_path = Path(args.input_mgf)
    output_folder = Path(args.output_dir)

    output_folder.mkdir(parents=True, exist_ok=True)

    if args.output_name:
        filename = (
            args.output_name
            if args.output_name.endswith(".hdf")
            else f"{args.output_name}.hdf"
        )
    else:
        filename = f"{mgf_file_path.stem}.hdf"

    precursor_df, fragment_df = MGFParser.construct_dataframes(
        str(mgf_file_path)
    )

    speclib = SpecLibFlat()
    speclib.precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()

    speclib.save_hdf(output_folder / filename)

    print(f"\nConversion completed:")
    print(f"Input: {mgf_file_path}")
    print(f"Output: {output_folder / filename}")
    print(f"Number of precursors: {len(precursor_df)}")
    print(f"Number of fragments: {len(fragment_df)}")


if __name__ == "__main__":
    main()
