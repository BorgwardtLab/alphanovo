"""Submit the Hydra-configured DDA search stage."""

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dda_search import submit_dda_search

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@hydra.main(version_base="1.3", config_path=str(REPOSITORY_ROOT / "config"), config_name="dda_search")
def main(config: DictConfig) -> None:
    """Compose required search inputs and submit one CPU stage.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the prepared DDA search workflow.
    """
    logger.info("DDA search config:\n{}", OmegaConf.to_yaml(config, resolve=True))
    job_id = submit_dda_search(config)
    logger.info("Submitted DDA search: {}", job_id)


if __name__ == "__main__":
    main()
