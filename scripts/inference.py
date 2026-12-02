#!/usr/bin/env python3
"""Run offline inference/evaluation from a checkpoint."""

from pathlib import Path

import hydra
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.dataset.dataset import BaseSpectraDataset, InMemoryDataset
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.runtime.mixins import DATASET_METRIC_COLUMNS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    format_metrics,
)
from alphanovo.utils.prediction_speclib_writer import (
    SpecLibWriter,
    annotate_predictions,
    attach_annotations,
    decode_prediction_table,
)


def _validate_config(config: DictConfig) -> None:
    """Validate that required inference config fields are set."""
    if config.inference.model.checkpoint is None:
        raise ValueError(
            "Checkpoint is required for inference, add it with python inference.py inference.model.checkpoint=..."
        )
    if config.inference.peak_path is None:
        raise ValueError("Peak path is required for inference, add it with python inference.py inference.peak_path=...")
    if config.inference.output_path is None:
        raise ValueError(
            "Output path is required for inference, add it with python inference.py inference.output_path=..."
        )


def _resolve_peak_paths(peak_path: str) -> tuple[list[Path], str]:
    """Resolve inference inputs from either HDF files or Arrow split directories."""
    path = Path(peak_path)
    if path.is_dir():
        hdf_files = sorted(path.glob("*.hdf"))
        if hdf_files:
            return hdf_files, path.stem

        arrow_shards = sorted(path.glob("data-*-of-*.arrow"))
        if arrow_shards:
            return [path], path.stem

        for split_name in ("validation", "test", "train"):
            split_dir = path / split_name
            split_arrows = sorted(split_dir.glob("data-*-of-*.arrow"))
            if split_arrows:
                return [split_dir], path.stem

        raise FileNotFoundError(f"No HDF files or Arrow shards found in {path}")

    return [path], path.stem


def _annotate_block(
    block: pd.DataFrame, config: DictConfig, alphabet: Alphabet, speclib_flat: SpecLibFlat | None
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Attach decoded peptides and, with spectra in memory, fragment annotations to one block of predictions."""
    decoded = decode_prediction_table(block, alphabet)
    block[PREDICTION_COLUMN_PEPTIDE_MODIFIED] = decoded[PREDICTION_COLUMN_PEPTIDE_MODIFIED]
    block[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = decoded["sequence"]
    if speclib_flat is None:
        return block, None
    annotations, library = annotate_predictions(
        predictions=block,
        decoded=decoded,
        speclib_flat=speclib_flat,
        workers=config.inference.annotation_workers,
        build_speclib=config.inference.save_speclib,
    )
    return attach_annotations(block, annotations), library


def _source_spectra(test_dataset: BaseSpectraDataset, config: DictConfig) -> SpecLibFlat | None:
    """Return the spectra that annotation matches against, or None for datasets that keep no spectrum table."""
    if isinstance(test_dataset, InMemoryDataset):
        return test_dataset.speclib_flat
    if config.inference.save_speclib:
        raise TypeError(
            f"inference.save_speclib needs the spectra in memory (HDF input); got {type(test_dataset).__name__}."
        )
    logger.warning(
        f"{type(test_dataset).__name__} keeps no spectrum table, so {PREDICTION_COLUMN_BAGS} and the precursor "
        "metrics are not computed; extend_fasta --require-full-coverage cannot use this output."
    )
    return None


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="inference")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.

    Predictions are decoded, annotated and written to the CSV and HDF in blocks of
    ``inference.export_block_spectra`` spectra, so that memory after decoding
    holds one block of prediction lists and annotated spectra. The CSV does not depend on
    the block size, and the HDF holds the same candidates and fragments.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    _validate_config(config)
    model_controller = ModelController(config)
    peak_paths, name = _resolve_peak_paths(config.inference.peak_path)
    model_controller.prepare_inference()
    predictions, _ = model_controller.predict_prepared(peak_paths)
    teardown_distributed()

    # Only rank 0 receives predictions; other ranks exit after prediction gathering.
    if not predictions:
        return

    if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
        raise RuntimeError("Test dataset is not initialized.")
    speclib_flat = _source_spectra(model_controller.datamodule.test_dataset, config)
    output_path = Path(config.inference.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    speclib_writer = SpecLibWriter(output_path / f"{name}.hdf")
    top_beams = []
    with (output_path / f"{name}_predictions.csv").open("w", newline="") as csv_file:
        for index, block in enumerate(model_controller.prediction_blocks(predictions)):
            annotated, block_library = _annotate_block(block, config, model_controller.model.alphabet, speclib_flat)
            if block_library is not None:
                speclib_writer.write(block_library)
            if config.inference.compute_metrics:
                metric_columns = annotated.columns.intersection(DATASET_METRIC_COLUMNS)
                top_beams.append(annotated.loc[annotated["beam_rank"] == 0, metric_columns])
            annotated.to_csv(csv_file, header=index == 0, index=False)
            del block, annotated, block_library

    if top_beams:
        metrics = model_controller.compute_dataset_metrics(pd.concat(top_beams, ignore_index=True))
        format_metrics(metrics).to_csv(output_path / f"{name}_metrics.csv")


if __name__ == "__main__":
    main()
