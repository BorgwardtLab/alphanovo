"""Stages shared by the DIA and DDA search workflows.

Both workflows run the same first two stages: inference once per HDF input,
then FASTA preparation, which combines the resulting peptide predictions,
applies the configured score and reference filters, and appends the remaining
peptides intact to the reference sequences. Each workflow then adds its own
search and analysis stages. This module selects stages, checks the inputs of
the shared stages and submits the selected stages as one Submitit chain in
which every stage waits for the previous one to succeed.
"""

import csv
import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from glob import glob, has_magic
from itertools import pairwise
from pathlib import Path

import submitit
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf

from alphanovo.cli.extend_fasta import extend_fasta, resolve_prediction_paths
from alphanovo.utils.reference_matching import FilterOptions

INFERENCE = "inference"
EXTEND_FASTA = "extend_fasta"

__all__ = [
    "EXTEND_FASTA",
    "INFERENCE",
    "inference_inputs",
    "read_acquisition_files",
    "require_files",
    "run_extend_fasta_job",
    "run_inference_job",
    "select_steps",
    "shared_stage_inputs",
    "submit_stages",
]


def _parse_stage[Step: StrEnum](steps: tuple[Step, ...], value: object, context: str) -> Step:
    for step in steps:
        if step.value == str(value):
            return step
    raise ValueError(f"Unknown search stage for {context}: {value!s}")


def select_steps[Step: StrEnum](config: DictConfig, steps: tuple[Step, ...]) -> tuple[Step, ...]:
    """Select one stage, or every stage from the configured starting point.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration with ``workflow.from_stage`` and ``workflow.only_stage``.
    steps : tuple of StrEnum
        The workflow's stages in execution order.

    Returns
    -------
    tuple of StrEnum
        Selected stages in execution order.
    """
    first = _parse_stage(steps, config.workflow.from_stage, "workflow.from_stage")
    only = config.workflow.only_stage
    if only is not None:
        if first is not steps[0]:
            raise ValueError("workflow.from_stage and workflow.only_stage cannot both select non-default stages.")
        return (_parse_stage(steps, only, "workflow.only_stage"),)
    return steps[steps.index(first) :]


def read_acquisition_files(source: str | list[str] | ListConfig) -> list[Path]:
    """Read acquisitions from a direct list or a CSV with a header and paths in its second column.

    Parameters
    ----------
    source : str, list of str or omegaconf.ListConfig
        Acquisition paths, or the path of a CSV whose rows hold a sample name
        and an acquisition path, or a glob matching acquisitions in filename order.

    Returns
    -------
    list of pathlib.Path
        Acquisitions in the configured order.
    """
    if isinstance(source, (list, ListConfig)):
        files = [Path(path) for path in source if path]
    elif has_magic(source):
        files = sorted(map(Path, glob(source)))
    else:
        with Path(source).open(newline="", encoding="utf-8") as handle:
            rows = csv.reader(handle)
            next(rows, None)
            files = [Path(row[1]) for row in rows if len(row) > 1 and row[1]]
    if not files:
        raise ValueError(f"No acquisitions found in {source}")
    return files


def inference_inputs(config: DictConfig) -> list[Path]:
    """Find the HDF files used by the inference array.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing ``paths.hdf_dir``.

    Returns
    -------
    list[pathlib.Path]
        HDF inputs sorted by path.
    """
    if config.paths.hdf_dir is None:
        raise ValueError("paths.hdf_dir is required when inference is selected.")
    hdf_files = sorted(Path(config.paths.hdf_dir).glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {config.paths.hdf_dir}")
    return hdf_files


def shared_stage_inputs(config: DictConfig, steps: tuple[StrEnum, ...]) -> tuple[list[tuple[str, Path]], list[Path]]:
    """Require an output directory and list the files that the selected inference and FASTA stages read.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Checkpoint, HDF directory, reference FASTAs and prediction paths.
    steps : tuple of StrEnum
        Selected stages.

    Returns
    -------
    tuple of list and list of pathlib.Path
        Described required files, and the HDF inputs of the inference array.
    """
    if config.paths.output_dir is None:
        raise ValueError("paths.output_dir is required.")
    required: list[tuple[str, Path]] = []
    hdf_files: list[Path] = []
    if INFERENCE in steps:
        if config.paths.checkpoint is None:
            raise ValueError("paths.checkpoint is required when inference is selected.")
        required.append(("checkpoint", Path(config.paths.checkpoint)))
        hdf_files = inference_inputs(config)
        required.extend(("HDF input", path) for path in hdf_files)
    if EXTEND_FASTA in steps:
        if not config.paths.reference_fastas:
            raise ValueError("paths.reference_fastas must contain at least one reference FASTA.")
        required.extend(("reference FASTA", Path(path)) for path in config.paths.reference_fastas)
        if INFERENCE not in steps:
            predictions = resolve_prediction_paths(config.paths.predictions)
            if not predictions:
                raise FileNotFoundError("No prediction CSV files matched paths.predictions.")
            required.extend(("prediction CSV", path) for path in predictions)
    return required, hdf_files


def require_files(required: Iterable[tuple[str, Path]]) -> None:
    """Raise for the first described file that does not exist.

    Parameters
    ----------
    required : iterable of tuple of str and pathlib.Path
        Descriptions and paths of required files.
    """
    for description, path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")


def run_inference_job(config: DictConfig, repository_root: Path, hdf_file: Path) -> None:
    """Predict peptides for one HDF file in an inference array.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Checkpoint, output directory and inference overrides.
    repository_root : pathlib.Path
        Working directory for the inference entry point.
    hdf_file : pathlib.Path
        Spectrum input for this array task.
    """
    overrides = list(config.inference.hydra_overrides)
    if not any(override.startswith("inference=") for override in overrides):
        overrides.insert(0, "inference.precursor_match_mode=window")
    command = [
        "uv",
        "run",
        "--no-sync",
        "alphanovo-inference",
        *overrides,
        "inference.compute_metrics=false",
        "logs.wandb.enable=false",
        "logs.tb.enable=false",
        "logs.csv.enable=false",
        "logs.comet.enable=false",
        f"inference.model.checkpoint={config.paths.checkpoint}",
        f"inference.output_path={Path(config.paths.output_dir) / 'predictions'}",
        f"inference.peak_path={hdf_file}",
    ]
    subprocess.run(command, cwd=repository_root, check=True)  # noqa: S603


def run_extend_fasta_job(config: DictConfig) -> None:
    """Append filtered peptide predictions to the reference FASTA.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Prediction paths, reference FASTAs, output directory, peptide filters
        and the CPU count of the ``extend_fasta`` stage, which sets the number
        of processes scanning the reference.
    """
    output_path = Path(config.paths.extended_fasta)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = extend_fasta(
        config.paths.predictions,
        [Path(path) for path in config.paths.reference_fastas],
        output_path,
        FilterOptions(
            score_min=float(config.filter.min_score),
            use_anchor_bags=bool(config.filter.use_anchor_bags),
            use_mass_equiv=bool(config.filter.mass_equiv),
            mass_equiv_max_substitutions=int(config.filter.mass_equiv_max_substitutions),
            carbamidomethyl_amines=bool(config.filter.carbamidomethyl_amines),
            require_full_coverage=bool(config.filter.require_full_coverage),
            remove_precursor_penalty=bool(config.filter.remove_precursor_penalty),
        ),
        workers=int(config.workflow.stages.extend_fasta.cpus_per_task),
    )
    logger.info("Wrote {} novel peptides to {}.", result.stats.appended, output_path)


def _base_job_id(job: submitit.Job) -> str:
    return str(job.job_id).split("_", maxsplit=1)[0]


def submit_stages(
    config: DictConfig,
    steps: tuple[StrEnum, ...],
    stage_calls: dict[str, tuple[Callable[..., None], tuple | list[tuple]]],
    manifest_name: str,
    dependencies: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, str]:
    """Submit the selected stages, each depending on the success of its prerequisites.

    Every stage runs ``function(config, *arguments)`` from ``stage_calls`` with
    the resolved configuration. A tuple supplies one job's arguments. A list
    of argument tuples supplies one job per array task. The job IDs are saved
    in ``paths.output_dir/manifest_name`` as a record of what was
    queued and no stage reads it to decide what to run.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Workflow configuration with ``paths.output_dir``, ``workflow.executor``
        and ``workflow.stages``.
    steps : tuple of StrEnum
        Selected stages in execution order.
    stage_calls : dict of str to tuple
        Function and extra arguments of every selected stage, or a list of
        argument tuples for an array.
    manifest_name : str
        File name of the submission record.
    dependencies : mapping of str to tuple of str, optional
        Prerequisite stages of each stage, listed before it in ``steps``. A stage waits for the
        selected prerequisites; unselected ones must already have completed. Without a mapping,
        each stage waits for the one before it.

    Returns
    -------
    dict of str to str
        Selected stage names mapped to their SLURM job IDs.
    """
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if INFERENCE in steps:
        resolved.paths.predictions = [str(Path(resolved.paths.output_dir) / "predictions" / "*_predictions.csv")]
    if dependencies is None:
        dependencies = {step.value: (previous.value,) for previous, step in pairwise(steps)}
    job_ids: dict[str, str] = {}
    for step in steps:
        executor = submitit.AutoExecutor(**OmegaConf.to_container(resolved.workflow.executor))
        executor.update_parameters(**OmegaConf.to_container(resolved.workflow.stages[step.value]))
        selected = [stage for stage in dependencies.get(step.value, ()) if stage in steps]
        if missing := [stage for stage in selected if stage not in job_ids]:
            raise ValueError(f"Stage {step} is listed before its prerequisites {missing}")
        prerequisites = [job_ids[stage] for stage in selected]
        if prerequisites:
            executor.update_parameters(slurm_dependency="afterok:" + ":".join(prerequisites))
        function, arguments = stage_calls[step.value]
        if isinstance(arguments, list):
            if not arguments:
                raise ValueError(f"No array tasks supplied for {step}")
            jobs = executor.map_array(function, [resolved] * len(arguments), *zip(*arguments, strict=True))
            job_id = _base_job_id(jobs[0])
        else:
            job_id = _base_job_id(executor.submit(function, resolved, *arguments))
        job_ids[step.value] = job_id
        logger.info("Submitted {} as SLURM job {}.", step.value, job_id)
    manifest_path = Path(resolved.paths.output_dir) / manifest_name
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"selected_stages": [step.value for step in steps], "job_ids": job_ids}
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote the submitted job IDs to {}.", manifest_path)
    return job_ids
