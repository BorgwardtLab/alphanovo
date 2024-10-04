import logging
from alphapeptseq.config import Config
from alphapeptseq.model.model_runner import ModelRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

config = Config("alphapeptseq/config.yaml")

with ModelRunner(config) as model_runner:
    logger.info("Starting training...")
    model_runner.train(
        "data/subset/training",
        "data/subset/validation",
    )
