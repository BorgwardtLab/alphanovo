"""Build Figure 5 from saved predictions, measured spectra and protein references.

The configured steps run the reference-only searches, filter predictions at a
pseudo-FDR calibrated on their accepted matches, select discovery peptides, run the
expanded searches, count accepted matches, assign taxonomy, check held-out recovery and
UHGP-90 clustering omissions, then draw the main figure and supplement. Large steps
run inside SLURM jobs; the same configuration supplies their paths and resources.

Run from the repository root::

    uv run python -m experiments.metaproteomics_explorations.metaproteome_workflow --help

``submit`` sends one stage to SLURM and prints its job ID; ``--after`` makes the
job wait for earlier jobs to succeed, so the stages can be chained in one go.
"""

import shlex
import subprocess
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from loguru import logger
from pyprojroot import here

from experiments.metaproteomics_explorations import metaproteome_clustering as clustering
from experiments.metaproteomics_explorations import metaproteome_inputs as inputs
from experiments.metaproteomics_explorations import metaproteome_render as rendering
from experiments.metaproteomics_explorations import metaproteome_screening as screening
from experiments.metaproteomics_explorations import metaproteome_search_results as reporting
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations import metaproteome_validation as validation

app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Processing steps that can run in separate SLURM jobs."""

    ALL = "all"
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
    return inputs.read_json(Path(config["output_root"]) / "inputs" / "COMPLETE.json")


def _sequence_preparation(config: dict) -> dict:
    return {**config, "output_root": str(Path(config["output_root"]) / "sequence_preparation")}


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
    root = Path(config["output_root"])
    prepared = inputs.read_json(root / "PREPARED.json")
    for row in prepared["searches"]:
        reporting.prepare_search(root, row["name"], output=root / "reporting" / "searches" / row["name"])
    reporting.aggregate_results(root, root / "reporting" / "summary")


def _validate(config: dict) -> None:
    root = Path(config["output_root"])
    validation.run_reinjection(root, root / "validation" / "reinjection")
    clustering.run(config, _raw(config), output=root / "validation" / "pooled")


def _render(config: dict) -> None:
    root = Path(config["output_root"])
    rendering.render(root, root / "artwork")


def execute(config: dict, stage: Stage, *, search_name: str | None = None, scope: str | None = None) -> None:
    """Run the selected processing steps in the current allocation.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration from ``metaproteome_inputs.load_config``.
    stage : Stage
        Step to run, or ``Stage.ALL`` for every step in order.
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
        Stage.TAXONOMY: lambda config: taxonomy.run(Path(config["output_root"]), config),
        Stage.VALIDATION: _validate,
        Stage.RENDER: _render,
    }
    stages = list(functions) if stage == Stage.ALL else [stage]
    scratch = Path(config["scratch_root"])
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="metaproteome-", dir=scratch) as temporary:
        configuration = {**config, "scratch_root": temporary}
        for selected in stages:
            logger.info("Figure 5 stage: {}", selected)
            functions[selected](configuration)


@app.command("run")
def run_cli(  # noqa: PLR0913
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option()] = Stage.ALL,
    search_name: Annotated[str | None, typer.Option()] = None,
    search_index: Annotated[int | None, typer.Option(min=0, hidden=True)] = None,
    scope: Annotated[str | None, typer.Option()] = None,
    scope_index: Annotated[int | None, typer.Option(min=0, hidden=True)] = None,
) -> None:
    """Run the analysis or one selected processing step."""
    configuration = inputs.load_config(config)
    if scope_index is not None:
        if stage != Stage.CANDIDATES or scope is not None:
            raise ValueError("An array scope index requires stage candidates without --scope")
        scope = list(screening.discovery_scopes(_raw(configuration)))[scope_index]
    if search_index is not None:
        if stage not in SEARCH_STAGES or search_name is not None:
            raise ValueError("An array search index requires a search stage without --search-name")
        search_name = _search_names(configuration, stage)[search_index]
    execute(configuration, stage, search_name=search_name, scope=scope)


@app.command("submit")
def submit_cli(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option(help="Stage to run; each stage requests its own resources")],
    search_name: Annotated[str | None, typer.Option()] = None,
    array_parallelism: Annotated[int, typer.Option(min=1, help="Array tasks running at once")] = 1,
    after: Annotated[list[str] | None, typer.Option(help="Job ID that must succeed first; repeatable")] = None,
) -> None:
    """Submit one processing step as a CPU SLURM job and print its job ID."""
    if stage == Stage.ALL:
        raise typer.BadParameter("submit one stage per job and chain them with --after", param_hint="--stage")
    configuration = inputs.load_config(config)
    if search_name is not None and stage not in SEARCH_STAGES:
        raise ValueError("--search-name is valid only for a search stage")
    array = stage == Stage.CANDIDATES or (stage in SEARCH_STAGES and search_name is None)
    if array_parallelism != 1 and not array:
        raise ValueError("--array-parallelism requires stage candidates, or a search stage without --search-name")
    resources = configuration["resources"]["stages"][stage.value]
    logs = Path(configuration["output_root"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-m",
        "experiments.metaproteomics_explorations.metaproteome_workflow",
        "run",
        "--config",
        str(config.resolve()),
        "--stage",
        stage.value,
    ]
    if search_name is not None:
        command.extend(["--search-name", search_name])
    thread_environment = ",".join(
        f"{name}={configuration['resources']['native_threads']}"
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    )
    arguments = [
        "sbatch",
        "--parsable",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={resources['cpus']}",
        f"--mem={resources['memory_gb']}G",
        f"--time={resources['timeout_minutes']}",
        f"--partition={configuration['slurm']['partition']}",
        f"--threads-per-core={configuration['slurm']['threads_per_core']}",
        f"--export=ALL,SLURM_CPU_BIND=none,{thread_environment}",
        f"--output={logs / '%j.log'}",
        f"--chdir={here()}",
        "--job-name=metaproteome",
    ]
    if configuration["slurm"]["account"] is not None:
        arguments.append(f"--account={configuration['slurm']['account']}")
    if after:
        arguments.append(f"--dependency=afterok:{':'.join(after)}")
    wrapped = shlex.join(command)
    if array:
        if stage in SEARCH_STAGES:
            tasks = len(_search_names(configuration, stage))
            wrapped += ' --search-index "$SLURM_ARRAY_TASK_ID"'
        else:
            rows = inputs.read_cohort(Path(configuration["cohort"]))
            raw = {"runs": rows, "folds": inputs.cohort_folds(rows, configuration["folds"])}
            tasks = len(screening.discovery_scopes(raw))
            wrapped += ' --scope-index "$SLURM_ARRAY_TASK_ID"'
        arguments.append(f"--array=0-{tasks - 1}%{array_parallelism}")
    arguments.extend(["--wrap", wrapped])
    result = subprocess.run(arguments, check=True, capture_output=True, text=True)  # noqa: S603
    typer.echo(result.stdout.strip())


if __name__ == "__main__":
    app()
