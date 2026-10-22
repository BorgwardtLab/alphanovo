#!/usr/bin/env python3
"""Run offline inference/evaluation from a checkpoint."""

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
)
from alphanovo.utils.prediction_speclib_writer import (
    annotate_predictions,
    attach_annotations,
    export_predictions_as_speclib,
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


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="inference")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    _validate_config(config)
    model_controller = ModelController(config)
    peak_paths, name = _resolve_peak_paths(config.inference.peak_path)
    results = model_controller.evaluate(peak_paths, name=name)
    teardown_distributed()

    # Only rank 0 receives results; other ranks exit after prediction gathering.
    if results is None:
        return

    alphabet = model_controller.model.alphabet

    results.predictions[PREDICTION_COLUMN_PEPTIDE_MODIFIED] = results.predictions["peptide_prediction"].apply(
        lambda tokens: alphabet.decode(tokens, remove_special_tokens=True)
    )
    results.predictions[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(x, remove_special_tokens=True, remove_modifications=True)
    )

    output_path = Path(config.inference.output_path)
    results.save(output_path)

    if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
        raise RuntimeError("Test dataset is not initialized.")
    test_dataset = model_controller.datamodule.test_dataset

    if isinstance(test_dataset, InMemoryDataset):
        annotations, library = annotate_predictions(
            results=results,
            alphabet=alphabet,
            speclib_flat=test_dataset.speclib_flat,
            build_speclib=config.inference.save_speclib,
        )
        results.predictions = attach_annotations(results.predictions, annotations)
        results.save(output_path)
        if library is not None:
            export_predictions_as_speclib(
                results=results,
                library=library,
                output_path=output_path / f"{results.name}.hdf",
            )
    elif config.inference.save_speclib:
        raise TypeError(
            f"inference.save_speclib needs the spectra in memory (HDF input); got {type(test_dataset).__name__}."
        )
    else:
        logger.warning(
            f"{type(test_dataset).__name__} keeps no spectrum table, so {PREDICTION_COLUMN_BAGS} and the precursor "
            "metrics are not computed; extend_fasta --require-full-coverage cannot use this output."
        )


if __name__ == "__main__":
    main()
