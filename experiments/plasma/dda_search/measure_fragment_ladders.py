"""Measure fragment ladders in the plasma DDA acquisitions.

Each MS2 spectrum contributes its 100 most intense peaks, or all peaks if fewer
are present. In increasing m/z order, link peaks separated by one residue mass
within 0.02 Da. The longest chain's length counts matched mass differences.
Repeat with the historical shifted masses as a control. Both lengths, the
number of selected peaks, acquisition name and scan number are written to
Parquet for the DDA ladder table.

Run from the repository root with the archived DDA mzML inputs::

    uv run python -m experiments.plasma.dda_search.measure_fragment_ladders measure \
        /fs/pool/pool-mann-projects/Lebedev/plasma_dda_search_20261109/uniprot_contaminants/spectra/*.mzML
"""

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from numba import njit
from pyteomics.mzml import MzML

from alphanovo.cli.dda_search import find_psm_reports
from alphanovo.constants.constants import MODIFICATIONS
from alphanovo.entrapment.accepted_psms import iter_accepted_psms
from alphanovo.utils.mass_equivalent import AA_MASS, CAM_MODIFICATION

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
    residue: AA_MASS[residue] + (MODIFICATIONS[f"[{CAM_MODIFICATION}]"] if residue == "C" else 0.0)
    for residue in CONTROL_SHIFTS_DA
}
MASSES_DA = np.sort(list(RESIDUE_MASSES.values()))
MASSES_DA_CONTROL = np.sort([mass + CONTROL_SHIFTS_DA[residue] for residue, mass in RESIDUE_MASSES.items()])
TOLERANCE_DA = 0.02
PEAKS_MAX = 100


app = typer.Typer()


@app.command("measure")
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


SCAN_KEY = ["run", "scan"]


@app.command("count")
def count_ladder_spectra(
    ladder_table: Path,
    reference_search: Path,
    expanded_search: Path,
    output: Path = Path("output/plasma/ladder_spectra/counts.tsv"),
) -> None:
    """Write scan counts and percentages for five-, six- and seven-peak ladders.

    Parameters
    ----------
    ladder_table : pathlib.Path
        Parquet with one row per acquisition and scan. Both ladder columns count mass differences.
    reference_search, expanded_search : pathlib.Path
        Reference and AlphaNovo-expanded search directories. Every accepted target PSM report
        beneath each counts, so one pooled search and one search per acquisition both work.
    output : pathlib.Path
        Destination TSV with one row per minimum peak count.
    """
    scans = pd.read_parquet(ladder_table, columns=[*SCAN_KEY, "ladder", "control_ladder"]).set_index(
        SCAN_KEY, verify_integrity=True
    )
    for column, search in (("reference_unexplained", reference_search), ("expanded_unexplained", expanded_search)):
        identified = _identified_scans(find_psm_reports(search))
        missing = identified.difference(scans.index)
        if len(missing):
            raise ValueError(f"{search} reports {len(missing)} scans absent from {ladder_table}")
        scans[column] = ~scans.index.isin(identified)

    rows = []
    for peaks_min in (5, 6, 7):
        steps_min = peaks_min - 1
        selected = scans.loc[scans["ladder"].ge(steps_min)]
        control = scans["control_ladder"].ge(steps_min)
        rows.append(
            {
                "peaks_min": peaks_min,
                "mass_steps_min": steps_min,
                "total_scans": len(scans),
                "residue_ladder_scans": len(selected),
                "shifted_control_scans": control.sum(),
                "shifted_control_pct_of_all_scans": 100 * control.mean(),
                "reference_unexplained": selected["reference_unexplained"].sum(),
                "reference_unexplained_pct": 100 * selected["reference_unexplained"].mean(),
                "expanded_unexplained": selected["expanded_unexplained"].sum(),
                "expanded_unexplained_pct": 100 * selected["expanded_unexplained"].mean(),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, sep="\t", index=False, float_format="%.6f")


def _identified_scans(reports: list[Path]) -> pd.MultiIndex:
    spectra = pd.Series([row["Spectrum"] for row, _ in iter_accepted_psms(reports, ["Spectrum"])], dtype=str)
    fields = spectra.str.extract(r"^(?P<run>.+)\.(?P<scan>\d+)\.\d+\.\d+$")
    return pd.MultiIndex.from_frame(fields.astype({"scan": int})).unique()


if __name__ == "__main__":
    app()
