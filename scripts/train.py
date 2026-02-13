import os
import sys
import time
import uuid
from pathlib import Path

import comet_ml  # noqa: F401
import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.model.distributed import get_world_size_and_rank
from alphanovo.runtime import ModelController

# Register custom resolvers for experiment IDs
# These ensure consistent IDs across job restarts (using SLURM_JOB_ID when available)
if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver(
        "wandb_id",
        lambda: os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4()),
    )

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver(
        "comet_key",
        lambda: os.environ.get("SLURM_JOB_ID", "").zfill(32)[:50]
        if os.environ.get("SLURM_JOB_ID")
        else uuid.uuid4().hex,
    )


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """Main training function for the model.

    This function sets up logging, initializes the model controller with the provided config,
    and trains the model using the specified training and validation data paths.
    The logging level is set based on whether debug mode is enabled.

    Args:
        config (DictConfig): Configuration object containing model, training, and logging parameters.
    """
    logger.remove()

    _, rank = get_world_size_and_rank()

    Path(config.logs.path).mkdir(parents=True, exist_ok=True)

    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=config.logs.level,
    )

    # Only add file sink on rank 0 to avoid race conditions in multi-GPU training
    # when log rotation triggers (multiple processes would try to rename the same file)
    if rank == 0:
        logger.add(
            Path(config.logs.path) / "logs.log",
            rotation="10 MB",
            compression="zip",
            level=config.logs.level,
        )

    logger.info(f"Running with the following config:\n {OmegaConf.to_yaml(config)}")
    tic = time.time()
    model_controller = ModelController(config)
    # Checkpoint discovery is handled automatically by the controller
    # based on config.training.resume_from_checkpoint (None/auto = auto-discover)
    model_controller.train(
        config.data.training_data_path,
        config.data.validation_data_path,
    )
    logger.info(f"Training completed in {time.time() - tic:.2f} seconds")


if __name__ == "__main__":
    main()
