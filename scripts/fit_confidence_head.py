#!/usr/bin/env python3
"""Post-training entry point for fitting a confidence head and storing it in the checkpoint.

Run this script after ``scripts/train.py`` on labelled spectra. It decodes the spectra using the
inference configuration (``config/inference_settings.yaml``), fits a :class:`ConfidenceHead` on
cut candidate lists, and writes the checkpoint with the head added (replacing any existing head).
"""

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.runtime import ModelController
from alphanovo.utils.io import resolve_peak_paths
from alphanovo.utils.logging import configure_logging


def _validate_config(config: DictConfig) -> None:
    """Fail loudly when required post-training inputs are missing."""
    if OmegaConf.is_missing(config.inference.model, "checkpoint") or config.inference.model.checkpoint is None:
        raise ValueError("Confidence-head fitting requires a trained checkpoint via inference.model.checkpoint=<path>.")
    if OmegaConf.is_missing(config.confidence_head, "spectra") or config.confidence_head.spectra is None:
        raise ValueError("Confidence-head fitting requires labelled spectra via confidence_head.spectra=<path>.")
    if OmegaConf.is_missing(config.confidence_head, "output") or config.confidence_head.output is None:
        raise ValueError(
            "Confidence-head fitting requires a destination checkpoint path via confidence_head.output=<path>."
        )


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="confidence_head")
def main(config: DictConfig) -> None:
    """Decode labelled spectra, fit the confidence head, and write the updated checkpoint."""
    _validate_config(config)
    output_path = Path(config.confidence_head.output)
    configure_logging(output_path.with_suffix(".log"), level=config.logs.level)
    peak_paths, _ = resolve_peak_paths(config.confidence_head.spectra)
    controller = ModelController(config)
    controller.fit_confidence_head(peak_paths, output_path)


if __name__ == "__main__":
    main()
