"""Execute saved inference configurations through the uv project environment."""

import json
import subprocess
from pathlib import Path

import torch
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import find_root

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging
from experiments.ablations.inference.validation import validate_inference_outputs

REPOSITORY = find_root("pyproject.toml", start=Path(__file__).resolve())


def execute_inference(config_path: Path, expected_checkpoint_step: int | None = None) -> None:
    """Run one saved Hydra configuration through the inference entry point.

    Parameters
    ----------
    config_path : pathlib.Path
        Resolved configuration saved from ``scripts.inference --cfg job --resolve``.
    expected_checkpoint_step : int or None, optional
        Require this completed optimizer-update count before running inference.
    """
    config_path = Path(config_path).resolve()
    config = OmegaConf.load(config_path)
    destination = (REPOSITORY / Path(config.logs.path).expanduser()).resolve()
    configure_logging(destination / "runner.log")
    logger.info("Running inference configuration: {}", config_path)
    validation_path = destination / "validation.json"
    validation_path.unlink(missing_ok=True)
    checkpoint_path = (REPOSITORY / Path(config.inference.model.checkpoint).expanduser()).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    checkpoint_step = int(checkpoint["global_step"])
    if expected_checkpoint_step is not None and checkpoint_step != expected_checkpoint_step:
        raise ValueError(f"Checkpoint step {checkpoint_step} differs from expected step {expected_checkpoint_step}.")
    alphabet = Alphabet.from_checkpoint(checkpoint, checkpoint_path)
    del checkpoint
    subprocess.run(  # noqa: S603
        [  # noqa: S607
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "scripts.inference",
            "--config-path",
            str(config_path.parent),
            "--config-name",
            config_path.stem,
            f"hydra.run.dir={json.dumps(str(destination))}",
        ],
        cwd=REPOSITORY,
        check=True,
    )
    summary = validate_inference_outputs(config, alphabet, REPOSITORY)
    summary.update({"config": str(config_path), "checkpoint": str(checkpoint_path), "global_step": checkpoint_step})
    validation_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Validated {} spectra; summary: {}", summary["predicted_spectra"], validation_path)
