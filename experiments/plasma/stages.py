"""Submit the plasma attribution or NCBI numbering stages from a resolved analysis configuration.

Run from the repository root with `uv run python -m experiments.plasma.stages --config analysis.yaml`.
For the archived NCBI domain preparation, add `--group ncbi`.
"""

from enum import StrEnum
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


class Group(StrEnum):
    """Independent workflows using the configured inputs."""

    ATTRIBUTION = "attribution"
    NCBI = "ncbi"
    CONTROLS = "controls"


def _references(config: DictConfig) -> None:
    scratch = Path(config.provenance.scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    build_airr_fastas.main(
        Path(config.workflow.airr_tables),
        Path(config.bcr.fasta.root),
        scratch,
        config.workflow.stages.airr_references.cpus_per_task,
    )


def _pairs(config: DictConfig) -> None:
    build_framework_pairs.main(
        Path(config.bcr.fasta.sequence_alignment_aa),
        Path(config.workflow.framework_pairs),
        build_framework_pairs.BATCH_ROWS_DEFAULT,
    )


def _number_airr(config: DictConfig) -> None:
    match_and_number_airr.number(
        matching_dir=Path(config.provenance.airr_matching_dir),
        output_dir=Path(config.workflow.output_root) / "airr/numbering",
        workers=config.workflow.stages.airr_number.cpus_per_task,
        batch_size=32,
        cpu=False,
    )


def _null_replicates(config: DictConfig, start: int, stop: int) -> None:
    framework_null.run(config, start, stop, config.workflow.stages.null_replicates.cpus_per_task, observed=start == 0)


def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    group: Group = Group.ATTRIBUTION,
    from_stage: Stage | None = None,
    through_stage: Stage | None = None,
) -> None:
    """Queue a contiguous range of stages and record their scheduler IDs."""
    settings = OmegaConf.create(load_config(config))
    resources = settings.workflow.stages
    if group == Group.NCBI:
        calls = {
            Stage.NCBI_MATCH: (match_ncbi.main, ()),
            Stage.NCBI_NUMBER: (number_ncbi.run, [(task,) for task in range(settings.ncbi_archive.shards)]),
        }
    elif group == Group.CONTROLS:
        calls = {Stage.PREPARE_CONTROLS: (shuffled_entrapment.prepare, ())}
    else:
        n = settings.framework_null.replicates
        calls = {
            Stage.AIRR_REFERENCES: (_references, ()),
            Stage.FRAMEWORK_PAIRS: (_pairs, ()),
            Stage.PROJECTION: (assign_canonical.main, (resources.projection.cpus_per_task,)),
            Stage.AIRR_MATCH: (match_and_number_airr.match, (resources.airr_match.cpus_per_task, 1000)),
            Stage.CASCADE: (run_cascade.main, ()),
            Stage.NULL_PREPARE: (framework_null.prepare, (resources.null_prepare.cpus_per_task,)),
            Stage.NULL_REPLICATES: (_null_replicates, [(i, min(i + 10, n)) for i in range(0, n, 10)]),
            Stage.NULL_SUMMARY: (framework_null.summarize, ()),
            Stage.AIRR_NUMBER: (_number_airr, ()),
            Stage.FIGURE_INPUTS: (figure_inputs, ()),
        }
    stages = tuple(calls)
    start = stages.index(from_stage) if from_stage is not None else 0
    stop = stages.index(through_stage) + 1 if through_stage is not None else len(stages)
    if start >= stop:
        raise typer.BadParameter("The final stage must follow the first stage")
    stages = stages[start:stop]
    settings.paths.output_dir = settings.workflow.output_root
    settings.workflow.executor.folder = str(Path(settings.paths.output_dir) / "logs/submitit/%j")
    submit_stages(settings, stages, calls, f"{stages[0]}_to_{stages[-1]}_jobs.json")


if __name__ == "__main__":
    typer.run(main)
