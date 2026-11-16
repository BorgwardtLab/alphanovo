"""Submit Figure 6 for the run 861759 MPNST predictions at one or more pseudo-FDR levels.

Each level is one SLURM chain whose jobs start when the previous one succeeds:

1. ``select``: accept the top-beam predictions whose scores pass each acquisition's
   pseudo-FDR threshold, calibrated on agreement with the MSFragger PSMs, and append them
   to the reference FASTA (``alphanovo.cli.pseudo_fdr``).
2. ``speclib`` and ``search``: build the spectral library and search the MPNST DIA runs
   (``alphanovo.cli.dia_search``).
3. ``tables``: classify the detections and attribute their sources (``tables.py``).
4. ``evidence``: slice the panel l DIA example from its raw file (``evidence.py``).
5. ``render``: draw the figure (``render.py``).

``figures.yaml`` holds the paths, settings and stage resources. Each job sets ``FIGURE6_FDR`` to
its level, which selects the level's output directory in that file. Run from the repository
root::

    uv run python -m experiments.dark_immunopeptidome.figure6_workflow --fdr 0.005 --fdr 0.01

``--from-stage`` resubmits a chain from a later stage and reuses the outputs before it.
"""

import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict
from pyprojroot import here

from alphanovo.cli import dia_search, pseudo_fdr, search
from alphanovo.utils.figures.config import load_config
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
    """Write the level's pseudo-FDR configuration and run the selection and FASTA extension.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration with the ``selection`` section built by :func:`workflow_config`.
    """
    path = Path(config.paths.output_dir) / "selection.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config.selection, path)
    pseudo_fdr.main(path)


def run_stage(config: DictConfig, stage: Callable[[Path], None]) -> None:
    """Run a Figure 6 stage that reads ``figures.yaml`` on the outputs of the configured level.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration whose ``selection.fdr`` is the pseudo-FDR level.
    stage : callable
        Stage entry point taking the path of ``figures.yaml``.
    """
    os.environ["FIGURE6_FDR"] = str(config.selection.fdr)
    stage(CONFIG)


def _selection(figure: dict, fdr: float) -> dict:
    inputs, settings = figure["inputs"], figure["settings"]
    predictions = sorted(inputs["predictions"].glob("*_predictions.csv"))
    acquisitions = {path.name.removesuffix("_predictions.csv"): str(path) for path in predictions}
    return {
        "fdr": fdr,
        "filtering": "group",
        "groups": {name: [name] for name in acquisitions},
        "mass_equiv_max_substitutions": settings["max_substitutions"],
        "paths": {"output_dir": str(figure["outputs"]["search"])},
        "psm_reports": [str(inputs["psm_report"])],
        "acquisitions": acquisitions,
        "extend_fasta": {
            "reference_fastas": [str(path) for path in inputs["reference_fastas"]],
            "options": settings["extension"],
            "workers": settings["stages"]["select"]["cpus_per_task"],
        },
    }


def workflow_config(fdr: float) -> DictConfig:
    """Compose the DIA search configuration of one level and add the Figure 6 stages.

    Parameters
    ----------
    fdr : float
        Pseudo-FDR level; ``FIGURE6_FDR`` is set to it for this process and the jobs it submits.

    Returns
    -------
    omegaconf.DictConfig
        ``config/dia_search.yaml`` with the Figure 6 overrides, stage resources and selection.
    """
    os.environ["FIGURE6_FDR"] = str(fdr)
    figure = load_config(CONFIG)["figure6"]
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
        config.selection = _selection(figure, fdr)
    return config


def submit(fdr: float, from_stage: Stage) -> dict[str, str]:
    """Submit one level's chain from ``from_stage`` and return the SLURM job IDs by stage."""
    config = workflow_config(fdr)
    steps = tuple(Stage)[tuple(Stage).index(from_stage) :]
    raw_files: list[Path] = []
    if Stage.SEARCH in steps:
        _, raw_files = dia_search.validate_static_inputs(config, (dia_search.DIASearchStep.SEARCH,))
    stage_calls = {
        Stage.SELECT: (select_predictions, ()),
        Stage.SPECLIB: (dia_search.run_speclib_job, (here(),)),
        Stage.SEARCH: (dia_search.run_search_job, (raw_files,)),
        Stage.TABLES: (run_stage, (tables.main,)),
        Stage.EVIDENCE: (run_stage, (evidence.extract_evidence,)),
        Stage.RENDER: (run_stage, (render.main,)),
    }
    return search.submit_stages(config, steps, stage_calls, "figure6_submission.json")


@app.command()
def main(
    fdr: Annotated[list[float], typer.Option(help="Pseudo-FDR level; repeat for several")],
    from_stage: Annotated[Stage, typer.Option(help="First stage to submit")] = Stage.SELECT,
) -> None:
    """Submit the Figure 6 chain for each pseudo-FDR level."""
    for level in fdr:
        logger.info("Pseudo-FDR {}: {}", level, submit(level, from_stage))


if __name__ == "__main__":
    app()
