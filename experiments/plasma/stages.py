"""Submit the plasma attribution or NCBI numbering stages from a resolved analysis configuration.

Attribution stages wait only for the stages whose outputs they read, so donor AIRR numbering and
the framework null run beside the cascade's successors, and each null replicate is its own task.

Run from the repository root with `uv run python -m experiments.plasma.stages --config analysis.yaml`.
For the archived NCBI domain preparation, add `--group ncbi`.
"""

from collections.abc import Callable
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Annotated

import typer
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.search import submit_stages
from experiments.plasma.airr_references import build_airr_fastas, build_framework_pairs
from experiments.plasma.dia_search import shuffled_entrapment
from experiments.plasma.figures.prepare_figure_data import figure_inputs
from experiments.plasma.ig_annotation import match_and_number_airr, match_ncbi, number_ncbi
from experiments.plasma.provenance import assign_canonical, framework_null, run_cascade
from experiments.plasma.provenance.provenance_common import load_config


class Stage(StrEnum):
    """Plasma jobs in dependency order within each analysis."""

    AIRR_REFERENCES = "airr_references"
    FRAMEWORK_PAIRS = "framework_pairs"
    PROJECTION = "projection"
    AIRR_MATCH = "airr_match"
    CASCADE = "cascade"
    NULL_PREPARE = "null_prepare"
    NULL_REPLICATES = "null_replicates"
    NULL_SUMMARY = "null_summary"
    AIRR_NUMBER = "airr_number"
    FIGURE_INPUTS = "figure_inputs"
    NCBI_MATCH = "ncbi_match"
    NCBI_NUMBER = "ncbi_number"
    PREPARE_CONTROLS = "prepare_controls"


# Attribution stages whose outputs each attribution stage reads.
ATTRIBUTION_DEPENDENCIES = {
    Stage.FRAMEWORK_PAIRS: (Stage.AIRR_REFERENCES,),
    Stage.AIRR_MATCH: (Stage.AIRR_REFERENCES, Stage.PROJECTION),
    Stage.CASCADE: (Stage.PROJECTION, Stage.AIRR_MATCH, Stage.FRAMEWORK_PAIRS),
    Stage.NULL_PREPARE: (Stage.PROJECTION, Stage.AIRR_MATCH, Stage.FRAMEWORK_PAIRS, Stage.CASCADE),
    Stage.NULL_REPLICATES: (Stage.NULL_PREPARE,),
    Stage.NULL_SUMMARY: (Stage.NULL_REPLICATES,),
    Stage.AIRR_NUMBER: (Stage.AIRR_MATCH,),
    Stage.FIGURE_INPUTS: (Stage.PROJECTION, Stage.AIRR_MATCH, Stage.CASCADE),
}


class Group(StrEnum):
    """Independent workflows using the configured inputs."""

    ATTRIBUTION = "attribution"
    NCBI = "ncbi"
    CONTROLS = "controls"


def _with_settings(stage: Callable[..., None], config: DictConfig, *task: int) -> None:
    """Hand a stage the resolved configuration as plain data, as its command line does."""
    stage(OmegaConf.to_container(config, resolve=True), *task)


def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    group: Group = Group.ATTRIBUTION,
    from_stage: Stage | None = None,
    through_stage: Stage | None = None,
) -> None:
    """Queue a contiguous range of stages and record their scheduler IDs."""
    settings = OmegaConf.create(load_config(config))
    dependencies = None
    if group == Group.NCBI:
        calls = {
            Stage.NCBI_MATCH: (match_ncbi.run, ()),
            Stage.NCBI_NUMBER: (number_ncbi.run, [(task,) for task in range(settings.ncbi_archive.shards)]),
        }
    elif group == Group.CONTROLS:
        calls = {Stage.PREPARE_CONTROLS: (shuffled_entrapment.prepare, ())}
    else:
        n = settings.framework_null.replicates
        calls = {
            Stage.AIRR_REFERENCES: (build_airr_fastas.run, ()),
            Stage.FRAMEWORK_PAIRS: (build_framework_pairs.run, ()),
            Stage.PROJECTION: (assign_canonical.run, ()),
            Stage.AIRR_MATCH: (match_and_number_airr.match, ()),
            Stage.CASCADE: (run_cascade.run, ()),
            Stage.NULL_PREPARE: (framework_null.prepare, ()),
            Stage.NULL_REPLICATES: (framework_null.replicates, [(i,) for i in range(n)]),
            Stage.NULL_SUMMARY: (framework_null.summarize, ()),
            Stage.AIRR_NUMBER: (match_and_number_airr.number, ()),
            Stage.FIGURE_INPUTS: (figure_inputs, ()),
        }
        dependencies = ATTRIBUTION_DEPENDENCIES
    calls = {stage: (partial(_with_settings, function), arguments) for stage, (function, arguments) in calls.items()}
    stages = tuple(calls)
    start = stages.index(from_stage) if from_stage is not None else 0
    stop = stages.index(through_stage) + 1 if through_stage is not None else len(stages)
    if start >= stop:
        raise typer.BadParameter("The final stage must follow the first stage")
    stages = stages[start:stop]
    settings.paths.output_dir = settings.workflow.output_root
    submit_stages(settings, stages, calls, f"{stages[0]}_to_{stages[-1]}_jobs.json", dependencies)


if __name__ == "__main__":
    typer.run(main)
