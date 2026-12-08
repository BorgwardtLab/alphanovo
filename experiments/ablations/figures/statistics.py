"""Write ablation estimates, intervals and paired bootstrap draws."""

import csv
import json
from pathlib import Path

import numpy as np


def write_statistics(report: dict, draws: dict[str, np.ndarray], output_root: Path) -> None:
    """Save the analysis, ordered interval table and replicate arrays.

    Parameters
    ----------
    report : dict
        Analysis metadata and interval rows in their CSV column order.
    draws : dict of numpy.ndarray
        Paired bootstrap replicates keyed by panel.
    output_root : pathlib.Path
        Fresh directory for the three statistics files.
    """
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_root / "intervals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    np.savez_compressed(output_root / "paired_replicates.npz", **draws)
