"""
Module for converting HDF spectral library format back to MGF files.

This module provides functionality to load spectral libraries from HDF format
and write them out as MGF (Mascot Generic Format) files.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from tqdm import tqdm
from typing_extensions import Annotated

warnings.filterwarnings("ignore")

MOD_MAP = {
    "Oxidation@M": 15.995,
    "Deamidated@N": 0.984,
    "Deamidated@Q": 0.984,
    "Carbamidomethyl@C": 57.021,
    "Acetyl@Any_N-term": 42.011,
    "Carbamyl@Any_N-term": 43.006,
    "Gln->pyro-Glu@Q^Any_N-term": -17.027,
}

NTERM_MODS = {
    "Acetyl@Any_N-term",
    "Carbamyl@Any_N-term",
    "Gln->pyro-Glu@Q^Any_N-term",
}


def format_sequence_with_mods(
    sequence: str, mods_str: str, mod_sites_str: str
) -> str:
    """
    Formats the sequence string with modifications for the MGF SEQ field.

    Parameters
    ----------
    sequence : str
        The base amino acid sequence.
    mods_str : str
        Semicolon-separated string of modification names.
    mod_sites_str : str
        Semicolon-separated string of modification site indices (0-based for N-term, 1-based for residues).

    Returns
    -------
    str
        The formatted sequence string for MGF.
    """
    if not mods_str:
        return sequence

    mods = mods_str.split(";")
    sites = [int(s) for s in mod_sites_str.split(";")]

    site_to_mod = dict(zip(sites, mods))

    nterm_prefix = ""
    if 0 in site_to_mod:
        mod_name = site_to_mod[0]
        if mod_name in MOD_MAP:
            mass_shift = MOD_MAP[mod_name]
            nterm_prefix = (
                f"{mass_shift:+.3f}"
            )
        else:
            warnings.warn(
                f"Unknown N-terminal modification '{mod_name}', skipping."
            )

    result_sequence = ""
    for i, residue in enumerate(sequence):
        position = i + 1
        result_sequence += residue
        if position in site_to_mod:
            mod_name = site_to_mod[position]
            if mod_name in MOD_MAP:
                mass_shift = MOD_MAP[mod_name]
                result_sequence += (
                    f"{mass_shift:+.3f}"
                )
            else:
                warnings.warn(
                    f"Unknown modification '{mod_name}' at position {position}, skipping."
                )

    return nterm_prefix + result_sequence


def convert_speclib_to_mgf(input_hdf: Path, output_mgf: Path):
    """
    Loads a SpecLibFlat from HDF and writes it to an MGF file.

    Parameters
    ----------
    input_hdf : Path
        Path to the input HDF spectral library file.
    output_mgf : Path
        Path for the output MGF file.
    """
    print(f"Loading spectral library from {input_hdf}...")
    speclib = SpecLibFlat()
    try:
        speclib.load_hdf(input_hdf)
    except Exception as e:
        print(f"Error loading HDF file: {e}")
        raise typer.Exit(code=1)

    print(f"Loaded {len(speclib.precursor_df)} precursors.")
    print(f"Writing MGF to {output_mgf}...")

    precursor_df = speclib.precursor_df
    fragment_df = (
        speclib._fragment_df
    )

    with open(output_mgf, "w") as outfile:
        for idx, precursor in tqdm(
            precursor_df.iterrows(),
            total=len(precursor_df),
            desc="Writing MGF entries",
        ):
            pepmass = precursor["precursor_mz"]
            charge = int(precursor["charge"])
            rt = precursor.get("rt", 0.0)
            sequence = precursor["sequence"]
            mods = precursor.get("mods", "")
            mod_sites = precursor.get("mod_sites", "")
            frag_start = int(precursor["flat_frag_start_idx"])
            frag_end = int(precursor["flat_frag_stop_idx"])

            formatted_seq = format_sequence_with_mods(sequence, mods, mod_sites)

            fragments = fragment_df.iloc[frag_start:frag_end]

            outfile.write("BEGIN IONS\n")
            outfile.write(
                f"TITLE=Index={idx},SourceFile={input_hdf.stem}\n"
            )
            outfile.write(f"PEPMASS={pepmass}\n")
            outfile.write(f"CHARGE={charge}+\n")
            if rt > 0:
                outfile.write(f"RTINSECONDS={rt}\n")
            outfile.write(f"SEQ={formatted_seq}\n")

            for _, frag in fragments.iterrows():
                outfile.write(
                    f"{frag['mz']} {frag['intensity']}\n"
                )

            outfile.write("END IONS\n\n")

    print(f"Successfully wrote {len(precursor_df)} spectra to {output_mgf}")


def main():
    """Main function to handle CLI."""
    app = typer.Typer(
        help="Convert HDF spectral library files back to MGF format."
    )

    @app.command()
    def convert(
        input_hdf: Annotated[
            Path,
            typer.Argument(
                exists=True,
                file_okay=True,
                dir_okay=False,
                writable=False,
                readable=True,
                resolve_path=True,
                help="Path to the input HDF spectral library file.",
            ),
        ],
        output_mgf: Annotated[
            Path,
            typer.Argument(
                file_okay=True,
                dir_okay=False,
                writable=True,
                resolve_path=True,
                help="Path for the output MGF file.",
            ),
        ],
    ):
        """
        Converts a single HDF spectral library file to MGF format.
        """
        output_mgf.parent.mkdir(parents=True, exist_ok=True)
        convert_speclib_to_mgf(input_hdf, output_mgf)

    app()


if __name__ == "__main__":
    main()
