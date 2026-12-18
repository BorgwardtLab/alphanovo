"""Submit Figure 6 for the run 1009357 MPNST predictions at one or more predicted error levels.

Each level is one SLURM chain whose jobs start when the previous one succeeds:

1. ``select``: accept the top-beam predictions whose calibrated scores pass each acquisition's
   cutoff and append them to the reference FASTA (``alphanovo.cli.candidate_selection``).
2. ``controls``: pair the appended peptides and the reference forms with shuffled controls appended
   to the searched FASTA, as for plasma (``experiments.entrapment.shuffled_entrapment``).
3. ``speclib`` and ``search``: build the spectral library, with every appended peptide and control
   in its predicted forms and the reference forms, and search the MPNST DIA runs
   (``alphanovo.cli.dia_search``).
4. ``fdp``: estimate the false discovery proportion of both panels from their control hits.
5. ``tables``: classify the detections and attribute their sources (``tables.py``).
6. ``evidence``: slice the panel l DIA example from its raw file (``evidence.py``).
7. ``render``: draw the figure (``render.py``).

``figures.yaml`` holds the paths, settings and stage resources. Each job passes its level to
that file as ``predicted_error``, which names the level's output directory. Run from the repository root::

    uv run python -m experiments.dark_immunopeptidome.figure6_workflow --predicted-error 0.05

``--from-stage`` resubmits a chain from a later stage and reuses the outputs before it.
"""

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, cast

import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.cli import candidate_selection, dia_search, search
from experiments.dark_immunopeptidome import evidence, render, tables
from experiments.dark_immunopeptidome.mpnst_dia import contaminant_accessions, identifier_kind
from experiments.entrapment import shuffled_entrapment

CONFIG = Path(__file__).with_name("figures.yaml")
app = typer.Typer(add_completion=False)


class Stage(StrEnum):
    """Figure 6 stages in execution order."""

    SELECT = "select"
    CONTROLS = "controls"
    SPECLIB = "speclib"
    SEARCH = "search"
    FDP = "fdp"
    TABLES = "tables"
    EVIDENCE = "evidence"
    RENDER = "render"


def select_predictions(config: DictConfig) -> None:
    """Run the level's candidate selection and FASTA extension.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration with the ``selection`` section built by :func:`workflow_config`.
    """
    candidate_selection.run(config.selection)


def prepare_controls(config: DictConfig) -> None:
    """Write the searched FASTA and the predicted forms of its appended peptides and controls.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration with the ``shuffled_entrapment`` section built by :func:`workflow_config`.
    """
    shuffled_entrapment.prepare(cast("dict", OmegaConf.to_container(config, resolve=True)))


def estimate_fdp(config: DictConfig) -> None:
    """Write the false discovery proportions of the AlphaNovo and reference-form panels.

    Only a canonical or contaminant protein beside an appended peptide drops the detection from the
    AlphaNovo panel. Peptides that only noncanonical reference entries hold are appended as
    ``alphanovo_nc`` records, and HLA reannotation names those entries beside them.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration with the ``shuffled_entrapment`` and ``acceptance_policy`` sections.
    """
    settings = cast("dict", OmegaConf.to_container(config, resolve=True))
    contaminants = contaminant_accessions(
        [Path(path) for path in settings["shuffled_entrapment"]["contaminant_fastas"]]
    )
    shuffled_entrapment.analyze(settings, lambda identifier: identifier_kind(identifier, contaminants) != "other")


def run_stage(config: DictConfig, stage: Callable[[Path, float], None]) -> None:
    """Run a Figure 6 stage that reads ``figures.yaml`` on the outputs of the configured level.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration whose ``selection.predicted_error`` is the level.
    stage : callable
        Stage entry point taking the path of ``figures.yaml`` and the level.
    """
    stage(CONFIG, config.selection.predicted_error)


def _selection(figure: dict, predicted_error: float) -> dict:
    inputs, settings = figure["inputs"], figure["settings"]
    wells = [well for pair in settings["cell_line_wells"].values() for well in pair]
    names = sorted(settings["dda_acquisition"].format(well=well) for well in wells)
    acquisitions = {name: str(Path(inputs["predictions"]) / f"{name}_predictions.csv") for name in names}
    return {
        "predicted_error": predicted_error,
        "filtering": "group",
        "groups": {name: [name] for name in acquisitions},
        "paths": {"output_dir": figure["outputs"]["search"]},
        "acquisitions": acquisitions,
        "extend_fasta": {
            "reference_fastas": inputs["reference_fastas"],
            "options": settings["extension"],
            "workers": settings["stages"]["select"]["cpus_per_task"],
        },
    }


def workflow_config(predicted_error: float) -> DictConfig:
    """Compose the DIA search configuration of one level and add the Figure 6 stages.

    Parameters
    ----------
    predicted_error : float
        Bound on the mean predicted error of the accepted predictions, which names the output directory.

    Returns
    -------
    omegaconf.DictConfig
        ``config/dia_search.yaml`` with the Figure 6 overrides, stage resources and selection.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG.parent)):
        figures = compose(CONFIG.stem, overrides=[f"+predicted_error={predicted_error}"])
    figure = cast("dict", OmegaConf.to_container(figures.figure6, resolve=True))
    controls = figure["shuffled_entrapment"]
    overrides = [
        *figure["settings"]["search_overrides"],
        f"paths.output_dir={figure['outputs']['search']}",
        f"paths.dia_files={figure['inputs']['dia_files']}",
        f"paths.extended_fasta={controls['fasta']}",
        f"speclib.appended_forms={controls['appended_forms']}",
        f"speclib.reference_forms={controls['reference_forms']}",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        config = compose(config_name="dia_search", overrides=overrides)
    with open_dict(config):
        config.workflow.stages = OmegaConf.merge(
            OmegaConf.to_container(config.workflow.stages), figure["settings"]["stages"]
        )
        config.selection = _selection(figure, predicted_error)
        config.shuffled_entrapment = {
            **controls,
            "library_min_length": config.speclib.min_len,
            "library_max_length": config.speclib.max_len,
        }
        config.acceptance_policy = figure["settings"]["acceptance_policy"]
    return config


def submit(predicted_error: float, from_stage: Stage) -> dict[str, str]:
    """Submit one level's chain from ``from_stage`` and return the SLURM job IDs by stage."""
    config = workflow_config(predicted_error)
    steps = tuple(Stage)[tuple(Stage).index(from_stage) :]
    raw_files: list[Path] = []
    if Stage.SEARCH in steps:
        _, raw_files = dia_search.validate_static_inputs(config, (dia_search.DIASearchStep.SEARCH,))
    stage_calls = {
        Stage.SELECT: (select_predictions, ()),
        Stage.CONTROLS: (prepare_controls, ()),
        Stage.SEARCH: (dia_search.run_search_job, (raw_files,)),
        Stage.FDP: (estimate_fdp, ()),
        Stage.TABLES: (run_stage, (tables.main,)),
        Stage.EVIDENCE: (run_stage, (evidence.extract_evidence,)),
        Stage.RENDER: (run_stage, (render.main,)),
    }
    if Stage.SPECLIB in steps:
        python = dia_search.prepare_speclib_environment(here())
        stage_calls[Stage.SPECLIB] = (dia_search.run_speclib_job, (here(), python))
    return search.submit_stages(config, steps, stage_calls, "figure6_submission.json")


@app.command()
def main(
    predicted_error: Annotated[list[float], typer.Option(help="Predicted error level; repeat for several")],
    from_stage: Annotated[Stage, typer.Option(help="First stage to submit")] = Stage.SELECT,
) -> None:
    """Submit the Figure 6 chain for each predicted error level."""
    for level in predicted_error:
        logger.info("Predicted error {}: {}", level, submit(level, from_stage))


if __name__ == "__main__":
    app()
