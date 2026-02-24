#!/usr/bin/env python3
"""
Minimal working example for inference.

"""

from pathlib import Path

import hydra
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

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


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")
    _validate_config(config)

    model_controller = ModelController(config)
    if Path(config.inference.peak_path).is_dir():
        hdf_files = sorted(Path(config.inference.peak_path).glob("*.hdf"))
    else:
        hdf_files = [Path(config.inference.peak_path)]

    if config.inference.file_index is not None:
        idx = int(config.inference.file_index)
        if idx < 0 or idx >= len(hdf_files):
            raise ValueError(f"file_index={idx} out of range for {len(hdf_files)} files")
        selected = hdf_files[idx]
        logger.info(f"file_index={idx}: selected {selected.name} out of {len(hdf_files)} files")
        hdf_files = [selected]
        name = selected.stem
    else:
        name = Path(config.inference.peak_path).stem

    results = model_controller.evaluate(hdf_files, name=name)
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
