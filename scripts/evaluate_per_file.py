"""Evaluate a checkpoint on every speclib in a directory, one file at a time.

``scripts/inference.py`` pools a whole directory into one evaluation and reports one metrics
row for the pool. This script evaluates each file separately so that every input gets its own
metrics row.

The model is loaded once and reused across files; only the data module is rebuilt per file. Metrics
come from ``compute_dataset_metrics``, i.e. exactly the ``alphanovo.utils.metrics`` set that
``inference.py`` reports, computed on beam rank 0.

Usage
-----
uv run python scripts/evaluate_per_file.py \
    --checkpoint outputs/checkpoints/model.ckpt \
    --peak-dir   data/evaluation \
    --output-csv outputs/evaluation/per_file_metrics.csv
"""

import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.runtime.controller import ModelController
from alphanovo.runtime.mixins import DATASET_METRIC_COLUMNS
from alphanovo.utils.data import format_metrics
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def build_config(checkpoint: Path, overrides: list[str]) -> DictConfig:
    """Compose the inference config with the checkpoint bound.

    min_intensity=0.0 comes from ``config/inference.yaml`` and is asserted by the caller rather
    than re-set here, so a config drift fails loudly instead of being silently papered over. Decode
    settings are left to overrides and recorded per row, since both beam and greedy are valid.
    """
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        return compose(
            config_name="inference",
            overrides=[
                f"inference.model.checkpoint={checkpoint}",
                "inference.compute_metrics=true",
                *overrides,
            ],
        )


def discover_units(peak_dir: Path) -> list[Path]:
    """Return the evaluation units inside ``peak_dir``.

    Mirrors the two input shapes ``inference.py`` accepts: a directory of per-run speclib HDFs, or
    a directory whose subdirectories are Arrow splits. Each HDF, or each Arrow subdirectory, is one
    unit and gets its own metrics row.
    """
    hdf_paths = sorted(peak_dir.glob("*.hdf"))
    if hdf_paths:
        return hdf_paths
    arrow_dirs = sorted(p for p in peak_dir.iterdir() if p.is_dir() and any(p.glob("data-*-of-*.arrow")))
    if arrow_dirs:
        return arrow_dirs
    raise FileNotFoundError(f"No .hdf speclibs and no Arrow split subdirectories under {peak_dir}")


def dataset_type_of(units: list[Path]) -> str:
    """Return the dataset type that reads the units from :func:`discover_units`.

    Parameters
    ----------
    units : list of pathlib.Path
        Speclib HDFs, or Arrow split directories.

    Returns
    -------
    str
        ``in_memory`` for HDFs and ``streaming`` for Arrow splits.

    Example
    -------
    >>> from pathlib import Path
    >>> dataset_type_of([Path("run.hdf")])
    'in_memory'
    >>> dataset_type_of([Path("validation")])
    'streaming'
    """
    return "in_memory" if units[0].suffix == ".hdf" else "streaming"


@app.command()
def main(
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to evaluate.")],
    peak_dir: Annotated[Path, typer.Option(help="Directory of speclib HDFs, or of Arrow split subdirectories.")],
    output_csv: Annotated[Path, typer.Option(help="Destination per-file metrics CSV.")],
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Extra Hydra overrides.")] = None,
) -> None:
    """Write one metrics row per evaluation unit in ``peak_dir``."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output_csv.with_suffix(".log"))
    paths = discover_units(peak_dir)

    config = build_config(checkpoint, [f"data.dataset_type={dataset_type_of(paths)}", *(overrides or [])])
    if not config.inference.compute_metrics:
        raise ValueError(
            "Per-file evaluation scores labelled spectra; drop the inference.compute_metrics=false override."
        )
    if float(config.preprocessing.min_intensity) != 0.0:
        raise ValueError(f"Expected min_intensity=0.0 (no filtering), got {config.preprocessing.min_intensity}")
    if config.model.prediction_method == "greedy" and int(config.model.n_beams) != 1:
        raise ValueError(f"greedy decoding needs n_beams=1, got {config.model.n_beams}")
    logger.info(
        "checkpoint={} | n_beams={} | min_intensity={} | prediction_method={} | files={}",
        checkpoint.name,
        config.model.n_beams,
        config.preprocessing.min_intensity,
        config.model.prediction_method,
        len(paths),
    )

    controller = ModelController(config)
    controller.prepare_inference()

    rows: list[dict] = []
    for index, path in enumerate(paths, start=1):
        tic = time.time()
        predictions, _ = controller.predict_prepared([path])
        if not predictions:
            raise RuntimeError(f"No predictions returned for {path}")
        best = pd.concat(
            [
                block.loc[block["beam_rank"] == 0, block.columns.intersection(DATASET_METRIC_COLUMNS)]
                for block in controller.prediction_blocks(predictions)
            ],
            ignore_index=True,
        )
        metrics = format_metrics(controller.compute_dataset_metrics(best))
        rows.append(
            {
                "unit": path.name,
                "checkpoint": checkpoint.name,
                # Record how it was decoded so the CSV is self-describing.
                "prediction_method": str(config.model.prediction_method),
                "n_beams": int(config.model.n_beams),
                "n_spectra": len(best),
                "seconds": round(time.time() - tic, 1),
                **metrics["value"].to_dict(),
            }
        )
        # Free this unit's dataset before the next one loads, so two datasets
        # are never resident at once.
        controller.release_inference_data()
        pd.DataFrame(rows).to_csv(output_csv, index=False)
        logger.info(
            "[{}/{}] {} | {:,} spectra | {:.1f}s | {}",
            index,
            len(paths),
            path.name[:52],
            len(best),
            rows[-1]["seconds"],
            {k: round(v, 4) for k, v in metrics["value"].items() if "recall" in k or "acc" in k},
        )

    logger.info("Wrote {} rows to {}", len(rows), output_csv)


if __name__ == "__main__":
    app()
