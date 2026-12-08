"""Write paired operating-point counts and peptide-bootstrap inference differences."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.ablations.isolation_window.analysis import (
    METRICS,
    MODES,
    OPERATING_POINTS,
    PairedDataset,
    load_pairs,
    operating_points,
    paired_differences,
)

app = typer.Typer(no_args_is_help=True)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _analysis_tables(pairs: list[PairedDataset]) -> tuple[dict, list[dict], dict]:
    points, differences, datasets, spectra, draws = [], [], [], [], {}
    for pair in pairs:
        logger.info("Analyzing {}: {} spectra", pair.name, len(pair.spectrum_ids))
        points.extend(operating_points(pair))
        rows, replicates = paired_differences(pair, replicates=2000, seed=42)
        differences.extend(rows)
        draws[pair.name] = replicates
        datasets.append(
            {
                "name": pair.name,
                "regime": pair.regime,
                "n_spectra": len(pair.spectrum_ids),
                "n_backbones": len(np.unique(pair.backbones)),
                **pair.metadata,
            }
        )
        for index, identifier in enumerate(pair.spectrum_ids):
            spectra.append(
                {"dataset": pair.name, "spec_idx": int(identifier), "backbone": pair.backbones[index]}
                | {
                    f"{mode}_{key}": values[index, column].item()
                    for column, mode in enumerate(MODES)
                    for key, values in (("score", pair.scores), ("emitted", pair.emitted), ("correct", pair.correct))
                }
            )
    return (
        {"operating_points": points, "differences": differences, "paired_spectra": spectra},
        datasets,
        draws,
    )


def analyze(manifest: Path, output: Path) -> Path:
    """Analyze paired inference outputs into a fresh artifact directory.

    Parameters
    ----------
    manifest : pathlib.Path
        Analysis index locating paired metadata inference configurations.
    output : pathlib.Path
        Fresh destination for analysis artifacts.

    Returns
    -------
    pathlib.Path
        Analysis report containing the paired settings and measurement definitions.
    """
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "analysis.log")
    logger.info("Analyzing paired inference outputs: {}", manifest)
    pairs = load_pairs(manifest)
    tables, datasets, draws = _analysis_tables(pairs)
    for filename, rows in tables.items():
        _write_csv(output / f"{filename}.csv", rows)
    np.savez_compressed(output / "paired_replicates.npz", **draws)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest.resolve()),
        "checkpoint": pairs[0].metadata["checkpoint"],
        "datasets": datasets,
        "bootstrap": {
            "replicates": 2000,
            "seed": 42,
            "draw_size": "full_observed_backbone_count",
            "unit": "unmodified_I_to_L_backbone",
            "weighting": "spectrum_weighted",
            "interval": "paired_95_percentile",
            "undefined_precision": "interval_unavailable",
            "array_axes": ["replicate", list(OPERATING_POINTS), list(MODES), list(METRICS)],
        },
    }
    report_path = output / "analysis.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    logger.info(
        "Wrote {} operating points and {} paired metric differences: {}",
        len(tables["operating_points"]),
        len(tables["differences"]),
        output,
    )
    return report_path


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Analyze completed paired baseline profiles with the agreed bootstrap settings."""
    analyze(manifest, output)


if __name__ == "__main__":
    app()
