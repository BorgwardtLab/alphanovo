"""Configuration paths and required scientific values."""

from pathlib import Path

import pytest
from omegaconf.errors import InterpolationKeyError, MissingMandatoryValue

from alphanovo.utils.figures.config import load_config
from alphanovo.utils.figures.defaults import plot_settings


def test_config_resolves_paths_from_its_own_directory(tmp_path):
    (tmp_path / "layout.yaml").write_text("figure6:\n  size_mm: [180, 170]\n")
    config = tmp_path / "figures.yaml"
    config.write_text(
        "layout: layout.yaml\nroot: ./inputs\nfigure6:\n"
        "  inputs:\n    report: ${root}/report.parquet\n    fastas: [a.fa, b.fa]\n"
        "  outputs:\n    figure: ./outputs\n  settings:\n    max_pep: 0.01\n"
    )
    loaded = load_config(config)
    assert loaded["figure6"]["inputs"]["report"] == tmp_path / "inputs/report.parquet"
    assert loaded["figure6"]["inputs"]["fastas"] == [tmp_path / "a.fa", tmp_path / "b.fa"]
    assert loaded["figure6"]["outputs"]["figure"] == tmp_path / "outputs"
    assert loaded["figure6"]["settings"]["max_pep"] == 0.01
    assert loaded["layout"]["figure6"]["size_mm"] == [180, 170]


@pytest.mark.parametrize("value", ["???", "${absent}"])
def test_config_rejects_unresolved_values(tmp_path, value):
    config = tmp_path / "figures.yaml"
    config.write_text(f"layout: {value}\n")
    with pytest.raises((MissingMandatoryValue, InterpolationKeyError)):
        load_config(config)


def test_repository_config_uses_separate_layout_and_supplied_outputs():
    config = load_config(Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml")
    assert config["figure6"]["settings"]["max_substitutions"] == 2
    assert config["figure6"]["outputs"]["tables"] != config["figure6"]["outputs"]["figure"]
    assert config["figure6"]["inputs"]["source_matches"].parent == config["source_screen"]["outputs"]["directory"]

    assert (
        config["figure6"]["inputs"]["schematic"]
        == (Path(__file__).parents[2] / "experiments/dark_immunopeptidome/assets/fig6_schematic.pdf").resolve()
    )


def test_figure3_reads_the_figure6_population_and_the_tables_its_producers_write():
    experiments = Path(__file__).parents[2] / "experiments"
    config = load_config(experiments / "trustability/figures.yaml")
    assert config["mpnst"]["inputs"]["figure6_config"] == (experiments / "dark_immunopeptidome/figures.yaml").resolve()
    assert config["figure3"]["inputs"]["tables"] == config["mpnst"]["outputs"]["tables"]
    assert config["figure3"]["inputs"]["exemplar"] == config["mpnst"]["outputs"]["exemplar"]
    assert config["layout"]["figure3"]["width"] in plot_settings.preset_sizes
