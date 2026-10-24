#!/usr/bin/env python
"""Run scheduler experiments with explicit queue resource overrides.

Usage
-----
One B200 GPU on DAIS:
    uv run python experiments/scheduler_tests/run_scheduler_tests.py \\
        +scheduler_tests=1gpu_baseline hydra/launcher=slurm_dais_h200_gpu1 \\
        hydra.launcher.additional_parameters.gres=gpu:b200:1 -m

Eight B200 GPUs on one node:
    uv run python experiments/scheduler_tests/run_scheduler_tests.py \\
        +scheduler_tests=8gpu_1node hydra/launcher=slurm_dais_h200_gpu1 \\
        hydra.launcher.gpus_per_node=8 hydra.launcher.gpus_per_task=8 \\
        hydra.launcher.additional_parameters.gres=gpu:b200:8 -m

Sixteen B200 GPUs across two nodes:
    uv run python experiments/scheduler_tests/run_scheduler_tests.py \\
        +scheduler_tests=16gpu_2node hydra/launcher=slurm_dais_h200_gpu \\
        hydra.launcher.additional_parameters.gres=gpu:b200:8 -m

Local execution:
    uv run python experiments/scheduler_tests/run_scheduler_tests.py +scheduler_tests=1gpu_baseline

Queue presets and GPU-type overrides are documented in config/hydra/launcher/README.md.
"""

import os
import sys
import time
import uuid
from pathlib import Path

import comet_ml  # noqa: F401
import hydra
from hydra.core.config_search_path import ConfigSearchPath
from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.distributed import get_rank
from alphanovo.runtime import ModelController

# Directory containing this script and the scheduler_test configs
SCRIPT_DIR = Path(__file__).parent.absolute()


class SchedulerTestSearchPath(SearchPathPlugin):
    """Add scheduler_test configs to Hydra's search path."""

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        """Add the local directory to Hydra's config search path."""

        search_path.append(
            provider="scheduler-tests",
            path=f"file://{SCRIPT_DIR}",
        )


# Register custom resolvers for experiment IDs
if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver(
        "wandb_id",
        lambda: os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4()),
    )

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver(
        "comet_key",
        lambda: (
            os.environ.get("SLURM_JOB_ID", "").zfill(32)[:50] if os.environ.get("SLURM_JOB_ID") else uuid.uuid4().hex
        ),
    )


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "config"),
    config_name="train",
)
def main(config: DictConfig) -> None:
    """Run scheduler test training.

    Parameters
    ----------
    config : DictConfig
        Configuration object containing model, training, and logging parameters.
    """
    logger.remove()

    rank = get_rank()

    Path(config.logs.path).mkdir(parents=True, exist_ok=True)

    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=config.logs.level,
    )

    # Only add file sink on rank 0 to avoid race conditions in multi-GPU training
    if rank == 0:
        logger.add(
            Path(config.logs.path) / "logs.log",
            rotation="10 MB",
            compression="zip",
            level=config.logs.level,
        )

    # Log test configuration summary
    world_size = config.compute.devices * config.compute.num_nodes
    effective_batch = config.loaders.train_batch_size * config.training.accumulate_grad_batches * world_size
    logger.info(
        f"Scheduler test configuration:\n"
        f"  Devices: {config.compute.devices}\n"
        f"  Nodes: {config.compute.num_nodes}\n"
        f"  World size: {world_size}\n"
        f"  Batch size: {config.loaders.train_batch_size}\n"
        f"  Accumulate: {config.training.accumulate_grad_batches}\n"
        f"  Effective batch: {effective_batch}"
    )

    logger.info(f"Running with the following config:\n{OmegaConf.to_yaml(config)}")
    tic = time.time()
    model_controller = ModelController(config)
    model_controller.train(
        config.data.training_data_path,
        config.data.validation_data_path,
    )
    logger.info(f"Training completed in {time.time() - tic:.2f} seconds")


if __name__ == "__main__":
    # Register the search path plugin before Hydra initializes
    Plugins.instance().register(SchedulerTestSearchPath)
    main()
