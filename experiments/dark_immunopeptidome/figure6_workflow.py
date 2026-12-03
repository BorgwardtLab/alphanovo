"""Submit Figure 6 for the run 1009357 MPNST predictions at one or more predicted error levels.

Each level is one SLURM chain whose jobs start when the previous one succeeds:

1. ``select``: accept the top-beam predictions whose calibrated scores pass each acquisition's
   cutoff, drop those that contradict their MSFragger PSM, and append the rest to the
   reference FASTA (``alphanovo.cli.candidate_selection``).
2. ``speclib`` and ``search``: build the spectral library and search the MPNST DIA runs
   (``alphanovo.cli.dia_search``).
3. ``tables``: classify the detections and attribute their sources (``tables.py``).
4. ``evidence``: slice the panel l DIA example from its raw file (``evidence.py``).
5. ``render``: draw the figure (``render.py``).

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

from alphanovo.cli import candidate_selection, dia_search, search
from experiments.dark_immunopeptidome import evidence, render, tables

CONFIG = Path(__file__).with_name("figures.yaml")
app = typer.Typer(add_completion=False)


class Stage(StrEnum):
    """Figure 6 stages in execution order."""

    SELECT = "select"
    SPECLIB = "speclib"
    SEARCH = "search"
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
        "mass_equiv_max_substitutions": settings["max_substitutions"],
        "paths": {"output_dir": figure["outputs"]["search"]},
        "psm_reports": [inputs["psm_report"]],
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
    overrides = [
        *figure["settings"]["search_overrides"],
        f"paths.output_dir={figure['outputs']['search']}",
        f"paths.dia_files={figure['inputs']['dia_files']}",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        config = compose(config_name="dia_search", overrides=overrides)
    with open_dict(config):
        config.workflow.stages = OmegaConf.merge(
            OmegaConf.to_container(config.workflow.stages), figure["settings"]["stages"]
        )
        config.selection = _selection(figure, predicted_error)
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
        Stage.SEARCH: (dia_search.run_search_job, (raw_files,)),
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
