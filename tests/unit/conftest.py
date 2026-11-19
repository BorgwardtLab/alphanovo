"""Shared scientific settings for figure calculations."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


@pytest.fixture
def figure_settings():
    with initialize_config_dir(
        version_base="1.3", config_dir=str(Path(__file__).parents[2] / "experiments/dark_immunopeptidome")
    ):
        figures = compose("figures", overrides=["+fdr=0.01"])
    return OmegaConf.to_container(figures.figure6.settings, resolve=True)
