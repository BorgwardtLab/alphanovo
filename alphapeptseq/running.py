
import hydra
from pyprojroot import here

from alphapeptseq.model.model_runner import ModelRunner
from omegaconf import DictConfig

from loguru import logger


@hydra.main(
    version_base="1.3", config_path=str(here() / "config"), config_name="config"
)
def main(config: DictConfig) -> None:
    with ModelRunner(config) as model_runner:
        model_runner.train(
            config.data.training_data_path,
            config.data.validation_data_path,
        )
    logger.info("Training completed")

if __name__ == "__main__":
    main()
