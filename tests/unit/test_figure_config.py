"""Wiring between the stages of the Figure 3 and Figure 6 configurations."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationKeyError

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import figure6_workflow

REPOSITORY = Path(__file__).parents[2]


def compose_figures(experiment: str, overrides: list[str]):
    with initialize_config_dir(version_base="1.3", config_dir=str(REPOSITORY / "experiments" / experiment)):
        return compose("figures", overrides=overrides)


def test_repository_config_chains_each_level_from_selection_to_figure():
    with pytest.raises(InterpolationKeyError):
        OmegaConf.resolve(compose_figures("dark_immunopeptidome", []))
    config = compose_figures("dark_immunopeptidome", ["+predicted_error=0.05"])
    inputs, outputs = config.figure6.inputs, config.figure6.outputs
    search, tables = Path(outputs.search), Path(outputs.tables)
    assert {Path(path).parent.name for path in outputs.values()} == {"predicted_error_0.05"}
    assert len(set(outputs.values())) == len(outputs)
    for name in ("accepted_predictions", "reference_fasta", "manifest", "speclib"):
        assert Path(inputs[name]).parent == search
    assert Path(inputs.report).parent.parent == search
    assert config.mpnst.inputs.report == inputs.report
    assert Path(config.mpnst.inputs.detections) == tables / "mpnst_detections.csv"
    assert Path(config.mpnst.outputs.exemplar).parent.parent.name == "predicted_error_0.05"
    for name in ("schematic", "sorting_display", "gating"):
        assert (REPOSITORY / inputs[name]).is_file()


def test_figure3_reads_the_tables_its_producers_write():
    config = compose_figures("trustability", [])
    assert config.figure3.inputs.tables == config.mpnst.outputs.tables
    assert config.figure3.inputs.exemplar == config.mpnst.outputs.exemplar
    assert config.layout.figure3.width in plot_settings.preset_sizes


def test_figure6_workflow_adds_its_stages_and_selection_to_the_dia_search():
    config = figure6_workflow.workflow_config(0.05)
    output_dir = Path(config.paths.output_dir)
    assert output_dir.parent.name == "predicted_error_0.05"
    assert set(figure6_workflow.Stage) <= set(config.workflow.stages)
    assert config.selection.predicted_error == 0.05
    assert Path(config.selection.paths.output_dir) == output_dir
    cell_line_wells = compose_figures(
        "dark_immunopeptidome", ["+predicted_error=0.05"]
    ).figure6.settings.cell_line_wells
    wells = {name.rsplit("_", 1)[1] for name in config.selection.acquisitions}
    assert wells == {well for pair in cell_line_wells.values() for well in pair}


def test_figure6_search_reads_the_controls_and_forms_the_controls_stage_writes():
    config = figure6_workflow.workflow_config(0.05)
    controls = config.shuffled_entrapment
    assert Path(config.paths.extended_fasta).parent == Path(controls.target_dir)
    assert Path(config.speclib.appended_forms).parent == Path(controls.target_dir)
    assert Path(controls.source_fasta) == Path(config.paths.output_dir) / "extended.fasta"
    assert config.speclib.reference_forms == controls.reference_forms
    assert (controls.library_min_length, controls.library_max_length) == (
        config.speclib.min_len,
        config.speclib.max_len,
    )
    assert Path(controls.library_reference_forms).parent == Path(config.paths.output_dir)
