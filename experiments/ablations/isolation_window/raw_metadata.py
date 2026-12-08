"""Read recorded Thermo precursor and window metadata in the rawiso environment."""

import csv
import json
from pathlib import Path

from alpharaw.raw_access.pythermorawfilereader import RawFileReader


def _scan(reader: RawFileReader, scan_index: int) -> dict:
    scan_number = scan_index + 1
    event = reader.GetScanEventForScanNum(scan_number)
    centre = float(event.GetReaction(0).PrecursorMass)
    width = float(event.GetIsolationWidth(0))
    lower, upper = centre - width / 2, centre + width / 2
    target = (lower + upper) / 2
    mono, charge = reader.GetMS2MonoMzAndChargeFromScanNum(scan_number)
    order = reader.GetMSOrderForScanNum(scan_number)
    if order != 2:
        raise ValueError(f"Expected MS2 scan: {scan_number}, got {order}")
    return {
        "source_spec_idx": scan_index,
        "raw_scan_number": scan_number,
        "raw_recorded_centre": centre,
        "raw_recorded_width": width,
        "raw_isolation_window_target_mz": target,
        "raw_isolation_window_lower_offset": target - lower,
        "raw_isolation_window_upper_offset": upper - target,
        "raw_rt": reader.RTFromScanNum(scan_number),
        "raw_charge": charge,
        "raw_monoisotopic_mz": mono,
        "raw_ms_order": order,
    }


def extract_task(output: Path, task_index: int) -> None:
    """Extract the requested scans from one explicitly selected acquisition.

    Parameters
    ----------
    output : pathlib.Path
        Directory containing the acquisition tasks and raw output directory.
    task_index : int
        Index selecting an acquisition and its zero-based source scan indices.
    """
    task = json.loads((output / "acquisition_tasks.json").read_text())[task_index]
    reader = RawFileReader(task["source"])
    try:
        spectra = [
            {
                "dataset": task["dataset"],
                "metadata_project_name": task["project"],
                "normalized_raw_name": task["normalized_raw_name"],
                **_scan(reader, index),
            }
            for index in task["source_spec_idx"]
        ]
    finally:
        reader.Close()
    with (output / "raw" / f"{task_index:03d}.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(spectra[0]))
        writer.writeheader()
        writer.writerows(spectra)
