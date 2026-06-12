#!/usr/bin/env python3
"""Run offline inference/evaluation from a checkpoint."""

from pathlib import Path

import hydra
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import teardown_distributed
from alphanovo.runtime import ModelController
from alphanovo.utils.prediction_speclib_writer import export_predictions_as_speclib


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


def _apply_inference_run_config(config: DictConfig) -> None:
    """Apply inference-only runtime overrides from the inference config group."""
    run_config = OmegaConf.select(config, "inference.run")
    if run_config is None:
        return
    if not isinstance(run_config, DictConfig):
        raise TypeError("inference.run must be a mapping of top-level config overrides.")

    for key, value in run_config.items():
        OmegaConf.update(config, key, value, merge=True)


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    _apply_inference_run_config(config)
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

    results.predictions["peptide_prediction_detokenized"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True)
    )
    results.predictions["peptide_prediction_detokenized_unmodified"] = results.predictions["peptide_prediction"].apply(
        lambda x: alphabet.decode(torch.tensor(x), remove_special_tokens=True, remove_modifications=True)
    )

    # Export speclib first (if enabled) to compute sequence_with_bags
    if config.inference.save_speclib:
        if model_controller.datamodule is None or model_controller.datamodule.test_dataset is None:
            raise RuntimeError("Test dataset is not initialized; cannot export SpecLib.")
        speclib_path = Path(config.inference.output_path) / f"{results.name}.hdf"
        _, enriched = export_predictions_as_speclib(
            results=results,
            alphabet=alphabet,
            dataset=model_controller.datamodule.test_dataset,
            output_path=speclib_path,
        )
        # Add sequence_with_bags to predictions for CSV export
        if enriched is not None and "sequence_with_bags" in enriched.precursor_df.columns:
            bags_map = enriched.precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict()
            results.predictions["sequence_with_bags"] = results.predictions["spec_idx"].map(bags_map)

    results.save(Path(config.inference.output_path))


if __name__ == "__main__":
    main()
