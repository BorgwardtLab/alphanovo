"""Evaluate a checkpoint on every speclib in a directory, one file at a time.

``scripts/inference.py`` pools a whole directory into one evaluation, and the predictions frame
carries only ``spec_idx`` — a per-run scan number — so results from pooled runs cannot be split
back apart by source file. Per-file numbers therefore require per-file evaluation.

The model is loaded once and reused across files; only the data module is rebuilt per file. Metrics
come from ``_compute_dataset_metrics``, i.e. exactly the ``alphanovo.utils.metrics`` set that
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
from alphanovo.model.distributed import gather_all_predictions
from alphanovo.runtime.controller import ModelController
from alphanovo.utils.data import Results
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


@app.command()
def main(
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to evaluate.")],
    peak_dir: Annotated[Path, typer.Option(help="Directory of speclib HDFs, or of Arrow split subdirectories.")],
    output_csv: Annotated[Path, typer.Option(help="Destination per-file metrics CSV.")],
    predictions_dir: Annotated[Path | None, typer.Option(help="Optional directory for per-file predictions.")] = None,
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Extra Hydra overrides.")] = None,
) -> None:
    """Write one metrics row per evaluation unit in ``peak_dir``."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output_csv.with_suffix(".log"))
    paths = discover_units(peak_dir)

    config = build_config(checkpoint, list(overrides or []))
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
    controller._initialize_inference_trainer()
    controller.initialize_model(load_weights=True)

    if predictions_dir is not None:
        predictions_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for index, path in enumerate(paths, start=1):
        tic = time.time()
        controller.initialize_data_module(test_paths=[path])
        controller.datamodule.setup(stage="test")
        predictions = gather_all_predictions(controller.trainer.predict(controller.model, controller.datamodule))
        if not predictions:
            raise RuntimeError(f"No predictions returned for {path}")
        frame = controller._process_predictions(predictions)
        metrics = controller._compute_dataset_metrics(frame)

        # Results.format_metrics is the repo's flattener for dict-valued metrics; reusing it keeps
        # these column names identical to every other metrics CSV inference.py writes.
        result = Results(metrics=metrics, predictions=frame, name=path.stem)
        best = frame[frame["beam_rank"] == 0] if "beam_rank" in frame.columns else frame
        rows.append(
            {
                "unit": path.name,
                "checkpoint": checkpoint.name,
                # Record how it was decoded so the CSV is self-describing.
                "prediction_method": str(config.model.prediction_method),
                "n_beams": int(config.model.n_beams),
                "n_spectra": len(best),
                "seconds": round(time.time() - tic, 1),
                # metrics_df holds 0-dim torch tensors; cast so the CSV has real numbers.
                **{name: float(value) for name, value in result.metrics_df["value"].items()},
            }
        )
        if predictions_dir is not None:
            frame.to_parquet(predictions_dir / f"{path.stem}.parquet", index=False)
        pd.DataFrame(rows).to_csv(output_csv, index=False)
        logger.info(
            "[{}/{}] {} | {:,} spectra | {:.1f}s | {}",
            index,
            len(paths),
            path.name[:52],
            len(best),
            rows[-1]["seconds"],
            {k: round(float(v), 4) for k, v in result.metrics_df["value"].items() if "recall" in k or "acc" in k},
        )

    logger.info("Wrote {} rows to {}", len(rows), output_csv)


if __name__ == "__main__":
    app()
