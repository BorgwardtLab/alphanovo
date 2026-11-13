"""Shared scientific settings for figure calculations."""

from pathlib import Path

import pytest

from alphanovo.utils.figures.config import load_config


@pytest.fixture
def figure_settings(monkeypatch):
    monkeypatch.setenv("FIGURE6_FDR", "0.01")
    return load_config(Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml")["figure6"][
        "settings"
    ]
