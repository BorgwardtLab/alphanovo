"""Measure fragment ladders in the historical plasma DDA acquisitions.

Each MS2 spectrum contributes its 100 most intense peaks, or all peaks if fewer
are present. In increasing m/z order, link peaks separated by one residue mass
within 0.02 Da. The longest chain's length counts matched mass differences.
Repeat with the historical shifted masses as a control. Both lengths, the
number of selected peaks, acquisition name and scan number are written to
Parquet for the historical FragPipe coverage table.

Run from the repository root with the archived DDA mzML inputs::

    uv run python -m experiments.plasma.scripts.02_dda_search.measure_fragment_ladders \
        /fs/pool/pool-mann-projects/Lebedev/plasma_dda_search_20261109/uniprot_contaminants/spectra/*.mzML
"""

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from numba import njit
from pyteomics.mass import calculate_mass, std_aa_mass
from pyteomics.mzml import MzML

# I and L have the same mass. Each shift is attached to its historical residue.
CONTROL_SHIFTS_DA = {
    "G": 2,
    "A": 2,
    "S": 2,
    "P": -2,
    "V": 4,
    "T": 3,
    "L": -2,
    "N": 3,
    "D": 3,
    "Q": -2,
    "K": 2,
    "E": 4,
    "M": 3,
    "H": 2,
    "F": 2,
    "R": 2,
    "C": -2,
    "Y": 2,
    "W": 2,
}
RESIDUE_MASSES = {
    residue: std_aa_mass[residue] + (calculate_mass(formula="C2H3NO") if residue == "C" else 0.0)
    for residue in CONTROL_SHIFTS_DA
}
MASSES_DA = np.sort(list(RESIDUE_MASSES.values()))
MASSES_DA_CONTROL = np.sort([mass + CONTROL_SHIFTS_DA[residue] for residue, mass in RESIDUE_MASSES.items()])
TOLERANCE_DA = 0.02
PEAKS_MAX = 100


def measure_fragment_ladders(
    spectra: list[Path],
    output: Path = Path("output/plasma/ladder_spectra/scan_ladders.parquet"),
) -> None:
    """Write the longest residue and shifted-control ladders for each MS2 scan.

    Parameters
    ----------
    spectra : list of pathlib.Path
        DDA mzML acquisitions.
    output : pathlib.Path
        Destination per-scan Parquet table.
    """
    acquisitions = []
    for path in spectra:
        scans = []
        with MzML(str(path), use_index=False) as reader:
            for spectrum in reader:
                if spectrum["ms level"] == 2:
                    scan = int(spectrum["id"].rsplit("scan=", 1)[1])
                    mz = spectrum["m/z array"]
                    if len(mz) > PEAKS_MAX:
                        selected = np.argpartition(spectrum["intensity array"], -PEAKS_MAX)[-PEAKS_MAX:]
                        mz = mz[selected]
                    mz = np.sort(mz.astype(np.float64, copy=False))
                    scans.append(
                        (scan, len(mz), _longest_ladder(mz, MASSES_DA), _longest_ladder(mz, MASSES_DA_CONTROL))
                    )
        frame = pd.DataFrame(scans, columns=["scan", "peaks", "ladder", "control_ladder"])
        frame.insert(0, "run", path.stem)
        acquisitions.append(frame)
        logger.info("Measured fragment ladders in {} MS2 scans from {}", len(frame), path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(acquisitions, ignore_index=True).to_parquet(output, index=False)


@njit
def _longest_ladder(mz: np.ndarray, masses: np.ndarray) -> int:
    steps = np.zeros(len(mz), dtype=np.int32)
    longest = 0
    for end in range(1, len(mz)):
        for start in range(end - 1, -1, -1):
            difference = mz[end] - mz[start]
            if difference > masses[-1] + TOLERANCE_DA:
                break
            mass_index = np.searchsorted(masses, difference - TOLERANCE_DA)
            if mass_index < len(masses) and masses[mass_index] <= difference + TOLERANCE_DA:
                steps[end] = max(steps[end], steps[start] + 1)
        longest = max(longest, steps[end])
    return longest


if __name__ == "__main__":
    typer.run(measure_fragment_ladders)
