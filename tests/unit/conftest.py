"""Shared scientific settings for figure calculations."""

from pathlib import Path

import pytest

from alphanovo.utils.figures.config import load_config


@pytest.fixture
def figure_settings():
    figures = Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml"
    return load_config(figures, {"fdr": 0.01})["figure6"]["settings"]
