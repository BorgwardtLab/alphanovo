"""Build Figure 5 from saved predictions, measured spectra and protein references.

The configured steps run the reference-only searches, filter predictions at a
pseudo-FDR calibrated on their accepted matches, select discovery peptides, run the
expanded searches, count accepted matches, assign taxonomy, check held-out recovery and
UHGP-90 clustering omissions, then draw the main figure and supplement. Each step runs
in its own SLURM job with the resources of its ``workflow.stages`` entry.

Run from the repository root::

    uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow --help

``submit`` queues the steps as one chain in which every step waits for the previous one
to succeed, and prints their job IDs. ``run`` executes one step in the current allocation.
"""

from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, cast

import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.search import submit_stages
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import metaproteome_clustering as clustering
from experiments.metaproteomics_explorations import metaproteome_inputs as inputs
from experiments.metaproteomics_explorations import metaproteome_render as rendering
from experiments.metaproteomics_explorations import metaproteome_screening as screening
from experiments.metaproteomics_explorations import metaproteome_search_results as reporting
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations import metaproteome_validation as validation

app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Processing steps in execution order, each run in its own SLURM job."""

    REFERENCE_PREPARE = "reference-prepare"
    REFERENCE_SEARCH = "reference-search"
    INPUTS = "inputs"
    CANDIDATES = "candidates"
    PREPARE = "prepare"
    SEARCH = "search"
    REPORT = "report"
    TAXONOMY = "taxonomy"
    VALIDATION = "validation"
    RENDER = "render"


SEARCH_STAGES = (Stage.REFERENCE_SEARCH, Stage.SEARCH)


def _raw(config: dict) -> dict:
    return json2dict(Path(config["paths"]["output_dir"]) / "inputs" / "COMPLETE.json")


def _sequence_preparation(config: dict) -> dict:
    output_dir = str(Path(config["paths"]["output_dir"]) / "sequence_preparation")
    return {**config, "paths": {**config["paths"], "output_dir": output_dir}}


def _candidates(config: dict, scope: str | None = None) -> None:
    raw = _raw(config)
    scopes = list(screening.discovery_scopes(raw))
    if scope is not None:
        if scope not in scopes:
            raise ValueError(f"Unknown discovery set: {scope}")
        scopes = [scope]
    for selected in scopes:
        logger.info("Discovery set: {}", selected)
        screening.prepare_scope(_sequence_preparation(config), raw, selected)


def _prepare(config: dict) -> None:
    raw = _raw(config)
    populations = screening.combine_candidates(_sequence_preparation(config), raw)
    inputs.prepare_searches(config, raw, populations)


def _search_names(config: dict, stage: Stage) -> list[str]:
    populations = inputs.search_populations(inputs.read_cohort(Path(config["cohort"])), config["folds"])
    return [population["name"] for population in inputs.select_searches(populations, expanded=stage == Stage.SEARCH)]


def _search(config: dict, stage: Stage, name: str | None = None) -> None:
    names = _search_names(config, stage)
    if name is not None:
        if name not in names:
            raise ValueError(f"Unknown search population for stage {stage}: {name}")
        names = [name]
    for selected in names:
        logger.info("Native search: {}", selected)
        inputs.search_one(config, selected)


def _report(config: dict) -> None:
    root = Path(config["paths"]["output_dir"])
    prepared = json2dict(root / "PREPARED.json")
    for row in prepared["searches"]:
        reporting.prepare_search(root, row["name"], output=root / "reporting" / "searches" / row["name"])
    reporting.aggregate_results(root, root / "reporting" / "summary")


def _validate(config: dict) -> None:
    root = Path(config["paths"]["output_dir"])
    validation.run_reinjection(root, root / "validation" / "reinjection")
    clustering.run(config, _raw(config), output=root / "validation" / "pooled")


def _render(config: dict) -> None:
    root = Path(config["paths"]["output_dir"])
    rendering.render(root, root / "artwork")


def execute(config: dict, stage: Stage, *, search_name: str | None = None, scope: str | None = None) -> None:
    """Run one processing step in the current allocation.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration with its own path under ``configuration``.
    stage : Stage
        Step to run.
    search_name : str or None, optional
        Single search for ``Stage.REFERENCE_SEARCH`` or ``Stage.SEARCH``.
    scope : str or None, optional
        Single discovery set for ``Stage.CANDIDATES``.
    """
    functions = {
        Stage.REFERENCE_PREPARE: inputs.prepare_reference_searches,
        Stage.REFERENCE_SEARCH: lambda config: _search(config, Stage.REFERENCE_SEARCH, search_name),
        Stage.INPUTS: inputs.prepare_inputs,
        Stage.CANDIDATES: lambda config: _candidates(config, scope),
        Stage.PREPARE: _prepare,
        Stage.SEARCH: lambda config: _search(config, Stage.SEARCH, search_name),
        Stage.REPORT: _report,
        Stage.TAXONOMY: lambda config: taxonomy.run(Path(config["paths"]["output_dir"]), config),
        Stage.VALIDATION: _validate,
        Stage.RENDER: _render,
    }
    scratch = Path(config["scratch_root"])
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="metaproteome-", dir=scratch) as temporary:
        logger.info("Figure 5 stage: {}", stage)
        functions[stage]({**config, "scratch_root": temporary})


def _run_job(config: DictConfig, stage: Stage, search_name: str | None = None, scope: str | None = None) -> None:
    execute(OmegaConf.to_container(config), stage, search_name=search_name, scope=scope)


def _job_arguments(config: dict, stage: Stage, search_name: str | None) -> tuple | list[tuple]:
    if stage in SEARCH_STAGES:
        names = [search_name] if search_name is not None else _search_names(config, stage)
        return [(stage, name) for name in names]
    if stage == Stage.CANDIDATES:
        rows = inputs.read_cohort(Path(config["cohort"]))
        scopes = screening.discovery_scopes({"runs": rows, "folds": inputs.cohort_folds(rows, config["folds"])})
        return [(stage, None, scope) for scope in scopes]
    return (stage,)


@app.command("run")
def run_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()],
    search_name: Annotated[str | None, typer.Option()] = None,
    scope: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Run one processing step in the current allocation."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        composed = compose(config.stem)
    configuration = cast("dict", OmegaConf.to_container(composed, resolve=True))
    configuration["configuration"] = str(config.resolve())
    execute(configuration, stage, search_name=search_name, scope=scope)


@app.command("submit")
def submit_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage | None, typer.Option(help="Submit only this step, using existing inputs")] = None,
    search_name: Annotated[str | None, typer.Option(help="Submit only this search of a search step")] = None,
) -> None:
    """Submit the processing steps as one SLURM chain and print their job IDs.

    Without ``--stage``, every step is queued, except ``reference-search`` when
    ``reference_searches`` links the reference-only searches of an earlier run. The
    candidates and search steps run one array task per discovery set or search.
    """
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        composed = compose(config.stem)
    configuration = cast("dict", OmegaConf.to_container(composed, resolve=True))
    configuration["configuration"] = str(config.resolve())
    if search_name is not None and stage not in SEARCH_STAGES:
        raise ValueError("--search-name is valid only for a search stage")
    root = Path(configuration["paths"]["output_dir"])
    if stage is not None:
        steps = (stage,)
    elif configuration["reference_searches"] is None:
        steps = tuple(Stage)
    else:
        steps = tuple(step for step in Stage if step != Stage.REFERENCE_SEARCH)
    if Stage.REFERENCE_PREPARE in steps:
        root.mkdir(parents=True, exist_ok=False)
    jobs = submit_stages(
        OmegaConf.create(configuration),
        steps,
        {step.value: (_run_job, _job_arguments(configuration, step, search_name)) for step in steps},
        "submitted_jobs.json" if stage is None else f"submitted_{stage.value}.json",
    )
    for name, job_id in jobs.items():
        typer.echo(f"{name}={job_id}")


if __name__ == "__main__":
    app()
