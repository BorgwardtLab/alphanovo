r"""Build Figure 5 from saved predictions, measured spectra and protein references.

The configured steps run the reference-only searches, filter predictions at a
calibrated score cutoff, select discovery peptides, pair the pooled candidates with shuffled
entrapment controls, run the expanded searches, count accepted matches and entrapment hits,
assign taxonomy, check held-out recovery and UHGP-90 clustering omissions, then draw the main
and supplementary figures. Each step runs in its own SLURM job with the resources of its
``workflow.stages`` entry.

Run from the repository root::

    uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow
    uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow \
        workflow.only_stage=search workflow.search_name=all12_B

``submit`` queues the selected stages in order and returns their job IDs. Each stage
waits for the previous one to succeed. Set ``workflow.from_stage`` to resume a chain, and
``workflow.search_name`` to run only that search in the chain's search stage.
"""

from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.search import select_steps, submit_stages
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations import metaproteome_clustering as clustering
from experiments.metaproteomics_explorations import metaproteome_inputs as inputs
from experiments.metaproteomics_explorations import metaproteome_render as rendering
from experiments.metaproteomics_explorations import metaproteome_screening as screening
from experiments.metaproteomics_explorations import metaproteome_search_results as reporting
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations import metaproteome_validation as validation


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


def _search_names(config: dict, stage: Stage, name: str | None = None) -> list[str]:
    populations = inputs.search_populations(inputs.read_cohort(Path(config["cohort"])), config["folds"])
    names = [population["name"] for population in inputs.select_searches(populations, expanded=stage == Stage.SEARCH)]
    if name is None:
        return names
    if name not in names:
        raise ValueError(f"{name} is not a search of stage {stage}; expected one of {', '.join(names)}")
    return [name]


def _search(config: dict, stage: Stage, name: str | None = None) -> None:
    for selected in _search_names(config, stage, name):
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
    clustering.run(config, _raw(config))


def _render(config: dict) -> None:
    root = Path(config["paths"]["output_dir"])
    rendering.render(root, root / "artwork")


def execute(config: dict, stage: Stage, *, search_name: str | None = None, scope: str | None = None) -> None:
    """Run one processing step in the current allocation.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration.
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
        return [(stage, name) for name in _search_names(config, stage, search_name)]
    if stage == Stage.CANDIDATES:
        rows = inputs.read_cohort(Path(config["cohort"]))
        scopes = screening.discovery_scopes({"runs": rows, "folds": inputs.cohort_folds(rows, config["folds"])})
        return [(stage, None, scope) for scope in scopes]
    return (stage,)


def submit(config: DictConfig) -> dict[str, str]:
    """Submit the selected Figure 5 stages as a SLURM dependency chain.

    A chain skips the reference search when ``reference_searches`` is set. The output
    directory may already exist, for example holding ``source_inputs`` or an ``archive``
    of an earlier run; each stage refuses to overwrite its own outputs.
    The candidates and search stages run one array task per discovery set or search;
    ``workflow.search_name`` limits the selected search stage to that search.

    Parameters
    ----------
    config : DictConfig
        Figure 5 inputs, stage selection and per-stage resources.

    Returns
    -------
    dict of str to str
        SLURM job ID for each submitted stage.
    """
    configuration = cast("dict", OmegaConf.to_container(config, resolve=True))
    only_stage = config.workflow.only_stage
    search_name = config.workflow.search_name
    root = Path(config.paths.output_dir)
    steps = select_steps(config, tuple(Stage))
    if only_stage is None and config.reference_searches is not None:
        steps = tuple(step for step in steps if step != Stage.REFERENCE_SEARCH)
    if search_name is not None and not set(steps) & set(SEARCH_STAGES):
        raise ValueError("workflow.search_name needs a selected search stage")
    stage_calls = {step.value: (_run_job, _job_arguments(configuration, step, search_name)) for step in steps}
    if Stage.REFERENCE_PREPARE in steps:
        root.mkdir(parents=True, exist_ok=True)
    return submit_stages(
        config,
        steps,
        stage_calls,
        "submitted_jobs.json" if only_stage is None else f"submitted_{only_stage}.json",
    )


@hydra.main(version_base="1.3", config_path=".", config_name="metaproteome")
def main(config: DictConfig) -> None:
    """Submit the configured Figure 5 stages and log their job IDs."""
    job_ids = submit(config)
    logger.info("Submitted Figure 5 stages: {}", job_ids)


if __name__ == "__main__":
    main()
