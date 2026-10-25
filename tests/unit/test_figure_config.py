"""Configuration paths and required scientific values."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationKeyError, MissingMandatoryValue

from alphanovo.utils.figures.config import load_config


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


def test_figure3_follows_figure6_population_and_gate_without_relocating_recorded_evidence(tmp_path):
    repository_config = Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml"
    original = load_config(repository_config)
    config = OmegaConf.load(repository_config)
    config.layout = str(repository_config.with_name("figure_layouts.yaml"))
    config.output_root = str(tmp_path / "new_outputs")
    config.figure6.settings.max_pep = 0.02
    path = tmp_path / "figures.yaml"
    OmegaConf.save(config, path)
    changed = load_config(path)
    assert changed["figure3"]["settings"]["max_pep"] == 0.02
    assert (
        changed["figure3"]["inputs"]["detections"] == changed["figure6"]["outputs"]["tables"] / "mpnst_detections.csv"
    )
    assert changed["figure3"]["inputs"]["accepted"] == original["figure3"]["inputs"]["accepted"]
    assert changed["figure3"]["outputs"]["tables"] == tmp_path / "new_outputs/figure3/tables"
