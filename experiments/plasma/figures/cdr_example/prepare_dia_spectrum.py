"""Read one actual DIA scan for each example, preserving its extraction provenance.

Run ``prepare_dia_spectrum.py --source SOURCE --output OUTPUT`` in the
existing AlphaRaw/Mono environment; both roots contain the UniProt evidence.
"""

import json
import re
import shutil
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.peptide import fragment

from experiments.plasma.figures.cdr_example.extract_dia_chromatograms import RawFileReader, match_fragments


def select_scan(receipt: dict, report_rt_min: float) -> int:
    """Return the nearest eligible scan's receipt index, breaking ties by scan number.

    Parameters
    ----------
    receipt : dict
        Extraction metadata containing aligned scans and retention times.
    report_rt_min : float
        DIA report retention time in minutes.

    Returns
    -------
    int
        Index into the receipt's scan and retention-time lists.
    """
    scans = np.asarray(receipt["selected_scans"], dtype=np.int64)
    times = np.asarray(receipt["selected_rt_min"], dtype=np.float64)
    if not 1 <= len(scans) <= 100_000 or scans.shape != times.shape or scans.ndim != 1:
        raise ValueError("Require a bounded aligned set of eligible scans and RTs")
    if not np.isfinite(times).all() or not np.isfinite(report_rt_min):
        raise ValueError("Scan and report retention times must be finite")
    if np.any(np.diff(scans) <= 0) or np.any(np.diff(times) <= 0):
        raise ValueError("Eligible scans and retention times must increase strictly")
    return min(range(len(scans)), key=lambda index: (abs(times[index] - report_rt_min), scans[index]))


def _read_targets(directory: Path) -> pd.DataFrame:
    targets = pd.read_csv(directory / "dia_targets.csv")
    if targets.empty or targets.fragment.duplicated().any():
        raise ValueError("Require nonempty unique library fragment identities")
    values = targets[["library_mz", "predicted_intensity"]].to_numpy()
    if not np.isfinite(values).all() or targets.library_mz.le(0).any() or targets.predicted_intensity.lt(0).any():
        raise ValueError("Invalid library mass or intensity")
    return targets


def _read_scan(receipt: dict, index: int) -> tuple[np.ndarray, np.ndarray, dict]:
    raw = Path(receipt["raw"]).resolve(strict=True)
    scan = int(receipt["selected_scans"][index])
    reader = RawFileReader(str(raw))
    try:
        if reader.GetMSOrderForScanNum(scan) != 2:
            raise ValueError("Selected eligible scan is no longer MS2")
        rt = float(reader.RTFromScanNum(scan))
        center = float(reader.GetPrecursorMassForScanNum(scan))
        width = float(reader.GetIsolationWidthForScanNum(scan))
        window = [center - width / 2, center + width / 2]
        if not window[0] <= receipt["parameters"]["precursor_mz"] <= window[1]:
            raise ValueError("Actual scan isolation window does not contain the selected precursor")
        mz, intensity = reader.GetCentroidMassListFromScanNum(scan)
        mz = np.asarray(mz, dtype=np.float64).copy()
        intensity = np.asarray(intensity, dtype=np.float64).copy()
    finally:
        reader.Close()
    return mz, intensity, {"scan_num": scan, "rt_min": rt, "isolation_window_mz": window}


def complete_fragment_grid(sequence: str, charge: int) -> pd.DataFrame:
    """Generate the complete unmodified b/y singly and doubly charged fragment grid.

    Parameters
    ----------
    sequence : str
        Actual unmodified DIA precursor sequence.
    charge : int
        Precursor charge, which must permit doubly charged fragments.

    Returns
    -------
    pd.DataFrame
        All backbone ions with their fragment identities and theoretical masses.
    """
    if not 2 <= len(sequence) <= 100 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Require a bounded unmodified standard-amino-acid sequence")
    if charge < 2:
        raise ValueError("The reference b/y 1+/2+ policy requires precursor charge at least two")
    precursor = pd.DataFrame({"sequence": [sequence], "mods": [""], "mod_sites": [""], "charge": [charge]})
    masses = fragment.create_fragment_mz_dataframe(
        precursor, ["b_z1", "b_z2", "y_z1", "y_z2"], batch_size=1, dtype=np.float64
    )
    records = []
    for column in masses:
        series, fragment_charge = column.split("_z")
        for index, mass in enumerate(masses[column]):
            number = index + 1 if series == "b" else len(sequence) - index - 1
            records.append({"fragment": f"{series}{number}(+{fragment_charge})", "library_mz": float(mass)})
    result = pd.DataFrame(records).sort_values("library_mz", kind="stable").reset_index(drop=True)
    assert len(result) == 4 * (len(sequence) - 1)
    assert result.library_mz.gt(0).all()
    return result


def _annotation_grid(targets: pd.DataFrame, settings: dict) -> pd.DataFrame:
    grid = complete_fragment_grid(settings["sequence"], settings["charge"])
    indexed = grid.set_index("fragment")
    if not set(targets.fragment) <= set(indexed.index):
        raise ValueError("Searched library contains ions outside the complete b/y grid")
    theoretical = indexed.loc[targets.fragment, "library_mz"].to_numpy()
    if not np.allclose(theoretical, targets.library_mz, rtol=2 * np.finfo(np.float32).eps, atol=0):
        raise ValueError("Searched library and sequence-specific theoretical masses disagree")
    grid["theoretical_mz"] = grid.library_mz
    grid["in_searched_library"] = grid.fragment.isin(targets.fragment)
    # Preserve the searched library's rounded masses for its existing XIC extraction targets.
    shared = targets.set_index("fragment").library_mz
    grid.loc[grid.in_searched_library, "library_mz"] = grid.loc[grid.in_searched_library, "fragment"].map(shared)
    return grid


def _fragment_rows(targets: pd.DataFrame) -> pd.DataFrame:
    parsed = [re.fullmatch(r"([by])([1-9][0-9]*)\(\+([1-9][0-9]*)\)", label) for label in targets.fragment]
    if any(match is None for match in parsed):
        raise ValueError("Expected b/y fragment labels such as b2(+1)")
    return pd.DataFrame(
        {
            "series": [match[1] for match in parsed],
            "number": [int(match[2]) for match in parsed],
            "charge": [int(match[3]) for match in parsed],
            "fragment": targets.fragment.to_numpy(),
            "mz": targets.library_mz.to_numpy(),
        }
    )


def spectrum_table(
    targets: pd.DataFrame, grid: pd.DataFrame, mz: np.ndarray, intensity: np.ndarray, settings: dict
) -> pd.DataFrame:
    """Annotate complete observed b/y ions independently of the searched prediction.

    Parameters
    ----------
    targets : pd.DataFrame
        Fragment identities, library masses and predicted intensities.
    grid : pd.DataFrame
        Complete b/y grid using the searched library's masses for shared ions.
    mz, intensity : np.ndarray
        Complete observed centroid spectrum for the selected single scan.
    settings : dict
        Explicit tolerance_ppm, scan_num and rt_min values.

    Returns
    -------
    pd.DataFrame
        Separately normalized measured/predicted rows with single-scan mass errors.
    """
    measured, ppm = match_fragments(mz, intensity, grid.library_mz.to_numpy(), settings["tolerance_ppm"])
    prediction = targets.predicted_intensity.to_numpy(dtype=np.float64)
    if measured.max() <= 0 or prediction.max() <= 0:
        raise ValueError("Both spectrum sides require positive signal")
    upper = _fragment_rows(grid).assign(
        source="measured",
        raw_intensity=measured,
        intensity=measured / measured.max(),
        ppm=ppm,
        observed_mz=np.where(measured > 0, grid.library_mz.to_numpy() * (1 + ppm / 1e6), np.nan),
        scan_num=settings["scan_num"],
        rt_min=settings["rt_min"],
    )
    lower = _fragment_rows(targets).assign(
        source="predicted",
        raw_intensity=prediction,
        intensity=prediction / prediction.max(),
        ppm=np.nan,
        observed_mz=np.nan,
        scan_num=np.nan,
        rt_min=np.nan,
    )
    assert upper.scan_num.eq(settings["scan_num"]).all()
    assert upper.rt_min.eq(settings["rt_min"]).all()
    return pd.concat([upper, lower], ignore_index=True)


def _prepare_example(source: Path, output: Path, example: dict) -> dict:
    directory = source / example["id"]
    receipt_path = directory / "dia_evidence_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    targets = _read_targets(directory)
    index = select_scan(receipt, example["dia_report_rt"])
    mz, intensity, scan = _read_scan(receipt, index)
    settings = {
        **scan,
        "tolerance_ppm": receipt["parameters"]["tolerance_ppm"],
        "sequence": example["dia_sequence"],
        "charge": example["dia_charge"],
    }
    grid = _annotation_grid(targets, settings)
    table = spectrum_table(targets, grid, mz, intensity, settings)
    destination = output / example["id"]
    grid.to_csv(destination / "dia_annotation_grid.csv", index=False)
    table.to_csv(destination / "dia_spectrum.csv", index=False)
    pd.DataFrame({"mz": mz, "intensity": intensity}).to_csv(destination / "dia_scan.csv", index=False)
    spectrum_receipt = {
        **scan,
        "sequence": example["dia_sequence"],
        "charge": example["dia_charge"],
        "raw_name": example["dia_run"],
        "raw": receipt["raw"],
        "report_rt_min": example["dia_report_rt"],
        "scan_selection": "Nearest eligible actual scan to report RT; distance ties use lower scan number",
        "tolerance_ppm": receipt["parameters"]["tolerance_ppm"],
        "normalization": "Each side divided by its own maximum; measured side includes only matched ions",
        "measured_peak_rule": "All matched complete b/y 1+/2+ ions without losses; independent of searched-library membership",
        "predicted_peak_rule": "All original searched-library targets with their existing predicted intensities",
        "annotation_target_count": int(table.source.eq("measured").sum()),
        "predicted_fragment_count": len(targets),
        "theoretical_grid": {
            "generator": "alphabase.peptide.fragment.create_fragment_mz_dataframe",
            "alphabase_version": version("alphabase"),
            "library_overlap": "Masses agree within two float32 epsilons; shared ions retain original library m/z",
        },
        "ppm_definition": "Signed error of each matched centroid in this single scan, not fragment-specific apices",
        "complete_raw_peak_count": len(mz),
        "matched_fragment_count": int(table.loc[table.source.eq("measured"), "intensity"].gt(0).sum()),
    }
    (destination / "dia_spectrum_receipt.json").write_text(
        json.dumps(spectrum_receipt, indent=2, allow_nan=False) + "\n"
    )
    return spectrum_receipt


def prepare(
    source: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> dict:
    """Copy staged UniProt evidence and add single-scan DIA spectra.

    Parameters
    ----------
    source, output : Path
        Existing evidence root and new, nonexistent output evidence root.

    Returns
    -------
    dict
        Receipts indexed by workflow and example identity.
    """
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(source) or "pool-mann-projects" in output.parts:
        raise ValueError("Output must be new staging storage outside source directories")
    shutil.copytree(source / "uniprot", output / "uniprot", symlinks=False)
    examples = json.loads((source / "uniprot" / "examples.json").read_text())
    if not 1 <= len(examples) <= 100:
        raise ValueError("Require a bounded nonempty example list")
    return {
        "uniprot": {
            example["id"]: _prepare_example(source / "uniprot", output / "uniprot", example) for example in examples
        }
    }


if __name__ == "__main__":
    typer.run(prepare)
