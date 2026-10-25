"""Shared scientific settings for figure calculations."""

from pathlib import Path

import pytest

from alphanovo.utils.figures.config import load_config


@pytest.fixture
def figure_settings():
    return load_config(Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml")["figure6"][
        "settings"
    ]


@pytest.fixture
def source_genera():
    return load_config(Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml")["source_screen"][
        "settings"
    ]["genera"]
