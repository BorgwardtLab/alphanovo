import sys
import time
from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here

from alphapeptseq.model.model_runner import ModelRunner


@hydra.main(
    version_base="1.3", config_path=str(here() / "config"), config_name="config"
)
def main(config: DictConfig) -> None:
    logger.remove()

    Path(config.logs.path).mkdir(parents=True, exist_ok=True)

    if config.debug:
        level = "TRACE"
    else:
        level = "INFO"

    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
    )

    logger.add(
        Path(config.logs.path) / "logs.log",
        rotation="10 MB",
        compression="zip",
        level=level,
    )


    tic = time.time()
    with ModelRunner(config) as model_runner:
        model_runner.train(
            config.data.training_data_path,
            config.data.validation_data_path,
        )
    logger.info(f"Training completed in {time.time() - tic:.2f} seconds")

if __name__ == "__main__":
    main()
