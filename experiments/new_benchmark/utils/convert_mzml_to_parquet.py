#!/usr/bin/env python3
"""Convert mzML files to Parquet format for Winnow.

This script uses pyteomics to load mzML files and convert them to the
Parquet format expected by Winnow.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

console = Console()
app = typer.Typer()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def convert_mzml_to_parquet(mzml_dir: Path, output_path: Path) -> int:
    """Convert mzML files to Parquet format for Winnow.

    Parameters
    ----------
    mzml_dir : Path
        Directory containing mzML files.
    output_path : Path
        Output Parquet file path.

    Returns
    -------
    int
        Number of spectra converted.
    """
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyteomics import mzml

    output_path.parent.mkdir(parents=True, exist_ok=True)

    mzml_files = sorted(mzml_dir.glob("*.mzML"))
    console.print(f"[cyan]Found {len(mzml_files)} mzML files[/cyan]")

    all_records = []

    for mzml_file in mzml_files:
        console.print(f"  Processing {mzml_file.name}...")
        experiment_name = mzml_file.stem

        with mzml.read(str(mzml_file)) as reader:
            for spectrum in reader:
                # Only process MS2 spectra
                if spectrum.get("ms level", 1) != 2:
                    continue

                scan_number = int(spectrum["id"].split("scan=")[-1].split()[0])

                # Get precursor info
                precursor_list = spectrum.get("precursorList", {}).get("precursor", [])
                if not precursor_list:
                    continue

                precursor = precursor_list[0]
                selected_ion = precursor.get("selectedIonList", {}).get("selectedIon", [{}])[0]

                precursor_mz = selected_ion.get("selected ion m/z", 0)
                precursor_charge = int(selected_ion.get("charge state", 0))

                if precursor_charge == 0:
                    continue

                # Get retention time
                scan_start_time = spectrum.get("scanList", {}).get("scan", [{}])[0].get("scan start time", 0)

                # Get m/z and intensity arrays
                mz_array = spectrum.get("m/z array", np.array([]))
                intensity_array = spectrum.get("intensity array", np.array([]))

                if len(mz_array) == 0:
                    continue

                # Create spectrum ID matching InstaNovo format
                spectrum_id = f"{experiment_name}:{scan_number}"

                # Calculate precursor mass from m/z and charge
                # mass = (mz * charge) - (charge * proton_mass)
                proton_mass = 1.007276
                precursor_mass = (precursor_mz * precursor_charge) - (precursor_charge * proton_mass)

                all_records.append(
                    {
                        "scan_number": scan_number,
                        "precursor_mz": float(precursor_mz),
                        "precursor_mass": float(precursor_mass),
                        "precursor_charge": precursor_charge,
                        "retention_time": float(scan_start_time),
                        "mz_array": mz_array.tolist(),
                        "intensity_array": intensity_array.tolist(),
                        "experiment_name": experiment_name,
                        "spectrum_id": spectrum_id,
                    }
                )

    console.print(f"[green]Converted {len(all_records)} MS2 spectra[/green]")

    # Create DataFrame and save as Parquet
    df = pd.DataFrame(all_records)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, output_path)

    console.print(f"[green]Saved to {output_path}[/green]")
    return len(all_records)


@app.command()
def main(
    mzml_dir: Annotated[
        Path,
        typer.Option("--mzml-dir", "-i", help="Directory containing mzML files"),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output Parquet file path"),
    ],
) -> None:
    """Convert mzML files to Parquet format for Winnow."""
    convert_mzml_to_parquet(mzml_dir, output)


if __name__ == "__main__":
    app()
