"""Configuration paths and required scientific values."""

from pathlib import Path

import pytest
from omegaconf.errors import InterpolationKeyError, MissingMandatoryValue

from alphanovo.utils.figures.config import load_config
from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import figure6_workflow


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


def test_config_keeps_symbolic_links_so_index_files_beside_them_stay_reachable(tmp_path):
    (tmp_path / "layout.yaml").write_text("{}\n")
    (tmp_path / "store").mkdir()
    (tmp_path / "store/genome.fa").write_text(">chr1\nACGT\n")
    (tmp_path / "ref").mkdir()
    (tmp_path / "ref/genome.fa").symlink_to(tmp_path / "store/genome.fa")
    (tmp_path / "ref/genome.fa.fai").write_text("chr1\t4\t6\t4\t5\n")
    config = tmp_path / "figures.yaml"
    config.write_text("layout: layout.yaml\nfigure6:\n  inputs:\n    genome: ref/../ref/genome.fa\n  outputs: {}\n")
    genome = load_config(config)["figure6"]["inputs"]["genome"]
    assert genome == tmp_path / "ref/genome.fa"
    assert Path(f"{genome}.fai").is_file()


@pytest.mark.parametrize("value", ["???", "${absent}"])
def test_config_rejects_unresolved_values(tmp_path, value):
    config = tmp_path / "figures.yaml"
    config.write_text(f"layout: {value}\n")
    with pytest.raises((MissingMandatoryValue, InterpolationKeyError)):
        load_config(config)


def test_repository_config_chains_each_level_from_selection_to_figure():
    figures = Path(__file__).parents[2] / "experiments/dark_immunopeptidome/figures.yaml"
    with pytest.raises(InterpolationKeyError):
        load_config(figures)
    config = load_config(figures, {"fdr": 0.005})
    inputs, outputs = config["figure6"]["inputs"], config["figure6"]["outputs"]
    assert {path.parent.name for path in outputs.values()} == {"fdr_0.005"}
    assert len(set(outputs.values())) == len(outputs)
    for name in ("accepted_predictions", "reference_fasta", "manifest"):
        assert inputs[name].parent == outputs["search"]
    assert inputs["report"].parent.parent == outputs["search"]
    assert config["mpnst"]["inputs"]["report"] == inputs["report"]
    assert config["mpnst"]["inputs"]["detections"] == outputs["tables"] / "mpnst_detections.csv"
    assert config["mpnst"]["outputs"]["exemplar"].parent.parent.name == "fdr_0.005"
    assert (
        inputs["schematic"]
        == (Path(__file__).parents[2] / "experiments/dark_immunopeptidome/assets/fig6_schematic.pdf").resolve()
    )


def test_figure3_reads_the_tables_its_producers_write():
    experiments = Path(__file__).parents[2] / "experiments"
    config = load_config(experiments / "trustability/figures.yaml")
    assert config["figure3"]["inputs"]["tables"] == config["mpnst"]["outputs"]["tables"]
    assert config["figure3"]["inputs"]["exemplar"] == config["mpnst"]["outputs"]["exemplar"]
    assert config["layout"]["figure3"]["width"] in plot_settings.preset_sizes


def test_figure6_workflow_adds_its_stages_and_selection_to_the_dia_search():
    config = figure6_workflow.workflow_config(0.005)
    output_dir = Path(config.paths.output_dir)
    assert output_dir.parent.name == "fdr_0.005"
    assert set(figure6_workflow.Stage) <= set(config.workflow.stages)
    assert config.selection.fdr == 0.005
    assert Path(config.selection.paths.output_dir) == output_dir
    cell_line_wells = load_config(figure6_workflow.CONFIG, {"fdr": 0.005})["figure6"]["settings"]["cell_line_wells"]
    wells = {name.rsplit("_", 1)[1] for name in config.selection.acquisitions}
    assert wells == {well for pair in cell_line_wells.values() for well in pair}
