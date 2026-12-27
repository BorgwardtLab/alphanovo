#!/usr/bin/env python3
"""Post-training entry point for fitting a confidence head and storing it in the checkpoint.

Run this script after ``scripts/train.py`` on labelled spectra. It decodes the spectra using the
inference configuration (``config/inference.yaml``), fits a :class:`ConfidenceHead` on
cut candidate lists, and writes the checkpoint with the head added (replacing any existing head).
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.runtime import ModelController
from alphanovo.utils.io import resolve_peak_paths
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.spectrum_inputs import check_inference_inputs


def _validate_config(config: DictConfig) -> None:
    """Fail loudly without a checkpoint, which ``config/inference/default.yaml`` leaves null."""
    if config.inference.model.checkpoint is None:
        raise ValueError("Confidence-head fitting requires a trained checkpoint via inference.model.checkpoint=<path>.")


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="inference")
def main(config: DictConfig) -> None:
    """Decode labelled spectra, fit the confidence head, and write the updated checkpoint."""
    _validate_config(config)
    output_path = Path(config.confidence_head.output)
    configure_logging(output_path.with_suffix(".log"), level=config.logs.level)
    peak_paths, _ = resolve_peak_paths(config.confidence_head.spectra)
    peak_paths = check_inference_inputs(config.data.dataset_type, peak_paths)
    controller = ModelController(config)
    controller.fit_confidence_head(peak_paths, output_path)


if __name__ == "__main__":
    main()
