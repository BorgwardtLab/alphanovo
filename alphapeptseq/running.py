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

wandb_config = {
    "project": "alphapeptseq",
    "entity": "hychin",
    "name": "mvp-1",
    "tags": ["baseline", "development"],
    "notes": "Initial training run",
}

with ModelRunner(config, wandb_config=wandb_config) as model_runner:
    model_runner.train(
        "data/subset/training",
        "data/subset/validation",
    )
