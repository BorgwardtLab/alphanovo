"""Write paired isolation-window inference tables without rendering figures.

Adapted from AlphaNovo isolation-window ``run.analyze``:
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/isolation_window/run.py
"""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.benchmark.isolation_window.analysis import (
    METRICS,
    MODES,
    OPERATING_POINTS,
    PairedDataset,
    load_pairs,
    native_curves,
    operating_points,
    paired_differences,
    sha256,
)
from experiments.benchmark.isolation_window.inference_evidence import validate_output_root

app = typer.Typer(no_args_is_help=True)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _verified_acquisition(path: Path | None, datasets: list[dict]) -> dict | None:
    if path is None:
        return None
    audit = json.loads(path.read_text())
    if audit["acquisition_verified"] is not True or audit["join"]["coverage"] != 1.0:
        raise ValueError("Acquisition evidence must verify every input spectrum.")
    if set(audit["species"]) != {dataset["name"] for dataset in datasets}:
        raise ValueError("Acquisition audit and inference cover different datasets.")
    for dataset in datasets:
        species = audit["species"][dataset["name"]]
        identity = species["window_hdf"]
        files = [item for item in dataset["files"] if Path(item["path"]).suffix == ".hdf"]
        if len(files) != 1 or Path(files[0]["path"]).resolve() != Path(identity["path"]).resolve():
            raise ValueError(f"Acquisition audit does not identify the inference input: {dataset['name']}")
        if sha256(Path(files[0]["path"])) != identity["sha256"]:
            raise ValueError(f"Acquisition input changed: {dataset['name']}")
        if species["mirror_comparison"]["original_columns_and_spectral_arrays_exact"] is not True:
            raise ValueError(f"Acquisition mirror differs from authoritative spectra: {dataset['name']}")
        if species["raw_acquisition"]["all_window_values_exact"] is not True:
            raise ValueError(f"Window values were not authenticated: {dataset['name']}")
        if species["raw_acquisition"]["all_retention_times_exact"] is not True:
            raise ValueError(f"Acquisition retention times differ: {dataset['name']}")
    return {"path": str(path.resolve()), "sha256": sha256(path), "verified_against_inference_inputs": True}


def _summary(points: list[dict], differences: list[dict], report: dict) -> str:
    paragraphs = [
        "# Recorded-window versus 50 ppm inference\n",
        f"This comparison uses the selected checkpoint `{Path(report['checkpoint']['path']).name}` "
        f"(SHA-256 `{report['checkpoint_sha256']}`). Intervals condition on these fixed weights; "
        "training-seed uncertainty is not estimated.\n",
        "## Methods\n",
        "Both precursor modes use exactly the same source spectra, labels, weights, preprocessing and "
        "decoding configuration; only precursor_match_mode changes. The full inference intervention "
        "affects decoding bounds, candidate selection and the native precursor-mismatch score penalty. "
        "Scores retain that penalty without transformation or recalibration. The precursor embedding "
        "uses the observed precursor m/z.\n",
        "Mass-matched correctness uses the production NOVOR matching implementation independently "
        "of confidence. Each saved truth is verified against the authoritative source sequence and "
        "modifications encoded with the actual inference Alphabet. The audit records its vocabulary "
        "and implementation identities. Reference backbones come from unmodified source labels "
        "with I normalized to L, preserving labels whose modifications have chemical token aliases.\n",
        "Precision is correct retained emissions divided by retained emissions. Recall is correct "
        "retained emissions divided by all evaluated spectra; coverage is retained emissions divided "
        "by all evaluated spectra. Empty predictions are not emissions. Native PR curves sweep every "
        "distinct emitted score, including negatives, admitting ties together. The zero-score point "
        "retains scores >= 0; the second point retains every emitted prediction. Zero-retained "
        "precision is undefined. Curves are empirical and have no bootstrap bands.\n",
        "Within each species, 2,000 paired bootstrap replicates (NumPy default_rng seed 42) draw "
        "the full observed number of unmodified I/L-normalized peptide backbones with replacement. "
        "Every associated spectrum receives its backbone multiplicity, shared by both modes. "
        "Rates remain spectrum-weighted. Pointwise 95% percentile intervals describe window-minus-ppm "
        "precision, recall and coverage differences at each operating point. Replicates with "
        "undefined precision are counted and retained as undefined; any such replicate makes the "
        "precision interval unavailable. Degenerate or single-backbone intervals are flagged "
        "rather than reported as available intervals.\n",
        "## Results\n",
        "| Species | Mode | Operating point | Spectra | Retained predictions | Precision (%) | Recall (%) | Coverage (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    paragraphs.extend(
        f"| {row['dataset']} | {row['mode']} | {row['operating_point']} | {row['n_spectra']} | "
        f"{row['n_retained']} | {row['precision'] * 100:.3f} | {row['recall'] * 100:.3f} | "
        f"{row['coverage'] * 100:.3f} |"
        for row in points
    )
    paragraphs.extend(
        [
            "",
            "| Species | Operating point | Metric | Window - ppm (pp) | 95% CI (pp) | Status |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    paragraphs.extend(
        f"| {row['dataset']} | {row['operating_point']} | {row['metric']} | {row['delta_pp']:.3f} | "
        f"[{row['lower_pp']:.3f}, {row['upper_pp']:.3f}] | {row['status']} "
        f"(undefined: {row['undefined_replicates']}/{row['n_replicates']}) |"
        for row in differences
    )
    paragraphs.extend(
        [
            "",
            "Off-centre label masses alone do not establish poor instrument mass accuracy. "
            "Acquisition, co-isolation and search-label selection require separate interpretation; "
            "these cohorts do not establish a causal search-engine effect.",
            "",
            f"Inference manifest SHA-256: `{report['manifest_sha256']}`.",
        ]
    )
    return "\n".join(paragraphs) + "\n"


def _analysis_tables(pairs: list[PairedDataset]) -> tuple[dict, list[dict], dict]:
    curves, points, differences, audits, spectra, draws = [], [], [], [], [], {}
    for pair in pairs:
        logger.info("Analyzing {}: {} spectra", pair.name, len(pair.spectrum_ids))
        curves.extend(native_curves(pair))
        points.extend(operating_points(pair))
        rows, replicates = paired_differences(pair, replicates=2000, seed=42)
        differences.extend(rows)
        draws[pair.name] = replicates
        audits.append(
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
        {"curves": curves, "operating_points": points, "differences": differences, "paired_spectra": spectra},
        audits,
        draws,
    )


def analyze(manifest: Path, output: Path, acquisition_audit: Path | None = None) -> Path:
    """Analyze a complete paired inference manifest into a fresh artifact directory.

    Parameters
    ----------
    manifest : pathlib.Path
        Existing complete metadata inference manifest.
    output : pathlib.Path
        Fresh destination outside input source directories.
    acquisition_audit : pathlib.Path, optional
        Acquisition evidence report to bind into the pairing audit.

    Returns
    -------
    pathlib.Path
        Pairing audit containing exact input, alphabet and output identities.
    """
    record = json.loads(manifest.read_text())
    output = validate_output_root(output, record["datasets"])
    acquisition = _verified_acquisition(acquisition_audit, record["datasets"])
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "analysis.log")
    logger.info("Verifying completed paired inference: {}", manifest)
    pairs, alphabet = load_pairs(manifest)
    tables, audits, draws = _analysis_tables(pairs)
    for filename, rows in tables.items():
        _write_csv(output / f"{filename}.csv", rows)
    np.savez_compressed(output / "paired_replicates.npz", **draws)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "checkpoint": record["checkpoints"]["baseline"],
        "checkpoint_sha256": sha256(Path(record["checkpoints"]["baseline"]["path"])),
        "alphabet": alphabet,
        "datasets": audits,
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
        "acquisition_audit": acquisition,
        "artifacts": {path.name: sha256(path) for path in sorted(output.glob("*.csv"))},
    }
    (output / "methods_results.md").write_text(_summary(tables["operating_points"], tables["differences"], report))
    report_path = output / "pairing_audit.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    logger.info(
        "Wrote {} native score thresholds and {} paired metric differences: {}",
        len(tables["curves"]),
        len(tables["differences"]),
        output,
    )
    return report_path


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
    acquisition_audit: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Analyze saved paired baseline profiles using the fixed bootstrap settings.

    Parameters
    ----------
    manifest : pathlib.Path
        Completed paired inference manifest.
    output : pathlib.Path
        Fresh directory for analysis tables and bootstrap draws.
    acquisition_audit : pathlib.Path, optional
        Verified acquisition evidence corresponding to the inference inputs.
    """
    analyze(manifest, output, acquisition_audit)


if __name__ == "__main__":
    app()
