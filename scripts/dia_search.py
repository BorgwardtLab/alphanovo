#!/usr/bin/env python3
"""Submit the Hydra-configured DIA search workflow."""

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.cli.dia_search import submit_dia_search_pipeline

REPOSITORY_ROOT = here()


@hydra.main(version_base="1.3", config_path=str(REPOSITORY_ROOT / "config"), config_name="dia_search")
def main(config: DictConfig) -> None:
    """Compose and submit the configured DIA search workflow.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA search workflow.
    """
    if "dia_files" not in config.paths:
        raise ValueError("Select a dataset with dia_search/dataset=<name>.")
    logger.info("DIA search config:\n{}", OmegaConf.to_yaml(config, resolve=True))
    job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
    logger.info("Submitted DIA search workflow: {}", job_ids)


if __name__ == "__main__":
    main()
