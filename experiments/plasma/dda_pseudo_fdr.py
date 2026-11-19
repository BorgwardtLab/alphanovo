"""Calibrate plasma prediction scores using reference DDA searches.

The existing plasma prediction CSVs identify the measured DDA mzML inputs. A
reference-only FragPipe search per acquisition supplies accepted spectrum labels. The shared
pseudo-FDR method selects a score cutoff for each acquisition and removes labelled
disagreements. A separate stage reads these saved predictions and extends the
human and contaminant FASTA with retained novel predictions for cohort DIA.
Each acquisition runs entirely in node-local scratch; completed or partial
search outputs are copied back before its workspace is removed.

Run from the repository root::

    uv run python -m experiments.plasma.dda_pseudo_fdr prepare
    uv run python -m experiments.plasma.dda_pseudo_fdr submit

``prepare`` validates inputs and writes the reference FASTA and resolved
configuration without submitting work. ``submit`` queues acquisition arrays
and CPU analysis stages with afterok dependencies.
Thresholds are written to ``selection/thresholds.csv`` under the output root.
"""

import json
import shutil
from dataclasses import asdict
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import pandas as pd
import submitit
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import find_root

from alphanovo.cli import dda_search, pseudo_fdr
from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta, load_reference_fasta
from alphanovo.cli.search import require_files
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence

ROOT = find_root("pyproject.toml", start=Path(__file__).parent)
CONFIG = Path(__file__).with_suffix(".yaml")
app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Sequential CPU stages of the plasma DDA comparison."""

    REFERENCE = "reference"
    SELECTION = "selection"
    FASTA = "fasta"


def _load_config(path: Path) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str(path.resolve().parent)):
        config = compose(config_name=path.stem)
    config.paths.output_dir = str((ROOT / config.paths.output_dir).resolve())
    return config


@app.command()
def prepare(config: Annotated[Path, typer.Option()] = CONFIG) -> None:
    """Validate the acquisitions and prepare their shared reference FASTA.

    Parameters
    ----------
    config : Path
        Experiment configuration composed over the shared DDA defaults.
    """
    configuration = _load_config(config)
    predictions = sorted(Path(configuration.plasma.prediction_dir).glob(configuration.plasma.prediction_pattern))
    if not predictions:
        raise FileNotFoundError("No plasma prediction files matched the configured pattern")
    acquisitions = {path.name.removesuffix("_predictions.csv"): str(path) for path in predictions}
    spectra = [Path(configuration.plasma.acquisition_dir) / f"{name}.mzML" for name in acquisitions]
    require_files(
        [
            *(("DDA acquisition", path) for path in spectra),
            *(("reference FASTA", Path(path)) for path in configuration.paths.reference_fastas),
            ("FragPipe", Path(configuration.tools.fragpipe)),
            ("Java", Path(configuration.tools.java_home) / "bin/java"),
            ("FragPipe workflow", Path(configuration.msfragger.workflow_template)),
        ]
    )
    configuration.acquisitions = acquisitions
    configuration.paths.dda_files = [str(path) for path in spectra]
    root = Path(configuration.paths.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    configure_logging(root / "workflow.log")
    reference = load_reference_fasta([Path(path) for path in configuration.paths.reference_fastas])
    with (root / "reference.fasta").open("x") as handle:
        for header, sequence in reference.items():
            handle.write(f">{header}\n{sequence}\n")
    OmegaConf.save(configuration, root / "config.yaml", resolve=True)
    logger.info("Prepared {} acquisitions at {}", len(acquisitions), root)


def _search(config: DictConfig, acquisition: str) -> None:
    root = Path(config.paths.output_dir)
    directory = root / "reference" / acquisition
    directory.mkdir(parents=True, exist_ok=False)
    source = root / "reference.fasta"
    spectrum = next(Path(path) for path in config.paths.dda_files if Path(path).stem == acquisition)
    with TemporaryDirectory(prefix="plasma-dda-", dir=config.paths.scratch_root) as temporary:
        workspace = Path(temporary)
        try:
            configure_logging(workspace / "workflow.log")
            shutil.copy2(source, workspace / "extended.fasta")
            search_config = OmegaConf.merge(config, {"paths": {"output_dir": str(workspace)}})
            prepared = dda_search.prepare_search_inputs(search_config, [spectrum], workspace / "extended.fasta")
            recorded = OmegaConf.merge(prepared, {"source_fasta": str(source), "source_acquisition": str(spectrum)})
            OmegaConf.save(recorded, workspace / "search.yaml", resolve=True)
            completed = dda_search.run_dda_search(prepared, scratch_root=workspace)
            (workspace / "search/COMPLETE.json").unlink()
        finally:
            shutil.copytree(workspace, directory, dirs_exist_ok=True)
        for group in ("inputs", "outputs"):
            completed[group] = {
                key: str(directory / Path(path).relative_to(workspace))
                if Path(path).is_relative_to(workspace)
                else path
                for key, path in completed[group].items()
            }
        completed["inputs"].update(source_fasta=str(source), acquisition_0=str(spectrum))
        (directory / "search/COMPLETE.json").write_text(json.dumps(completed, indent=2) + "\n")


def _select(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    selection = {
        "paths": {"output_dir": str(root / "selection")},
        "acquisitions": config.acquisitions,
        "groups": {name: [name] for name in config.acquisitions},
        "psm_reports": [str(path) for path in dda_search.find_psm_reports(root / "reference")],
        "fdr": config.selection.fdr,
        "filtering": config.selection.filtering,
        "mass_equiv_max_substitutions": config.selection.mass_equiv_max_substitutions,
    }
    path = root / "selection.yaml"
    OmegaConf.save(OmegaConf.create(selection), path, resolve=True)
    pseudo_fdr.main(path)


def _prepare_fasta_candidates(directory: Path) -> Path:
    """Separate residue sequences from accepted non-residue decoder outputs."""
    predictions = pd.read_csv(directory / "accepted_predictions.csv", keep_default_na=False, na_values=[""])
    sequences = predictions[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence, na_action="ignore")
    amino_acids = set(STANDARD_AMINO_ACIDS)
    valid = sequences.fillna("").map(lambda sequence: bool(sequence) and set(sequence) <= amino_acids)
    reasons = pd.Series("non_residue_sequence", index=predictions.index)
    reasons.loc[sequences.isna()] = "missing_sequence"
    reasons.loc[sequences.eq("")] = "empty_sequence"
    candidates = directory / "fasta_candidates.csv"
    predictions.loc[valid].to_csv(candidates, index=False)
    predictions.loc[~valid].assign(exclusion_reason=reasons.loc[~valid]).to_csv(
        directory / "invalid_prediction_exclusions.csv", index=False
    )
    return candidates


def _extend(config: DictConfig) -> None:
    directory = Path(config.paths.output_dir) / "selection"
    target = directory / "extended.fasta"
    if target.exists():
        raise FileExistsError(target)
    candidates = _prepare_fasta_candidates(directory)
    result = extend_fasta(
        [str(candidates)],
        [Path(path) for path in config.paths.reference_fastas],
        target,
        FilterOptions(**config.selection.options),
        workers=config.workflow.stages.fasta.cpus_per_task,
    )
    (directory / "fasta_stats.json").write_text(json.dumps(asdict(result.stats), indent=2) + "\n")
    logger.info("Appended {} peptides to {}", result.stats.appended, target)


def execute(config: DictConfig, stage: Stage) -> None:
    """Run one stage within its CPU allocation.

    Parameters
    ----------
    config : DictConfig
        Resolved configuration saved by ``prepare``.
    stage : Stage
        Score selection or FASTA extension.
    """
    root = Path(config.paths.output_dir)
    configure_logging(root / f"{stage.value}.log")
    if stage is Stage.SELECTION:
        _select(config)
    elif stage is Stage.FASTA:
        _extend(config)
    else:
        raise ValueError(f"Search stage {stage} requires an acquisition array")


@app.command()
def submit(
    config: Annotated[Path, typer.Option()] = CONFIG,
    from_stage: Annotated[Stage, typer.Option()] = Stage.REFERENCE,
) -> None:
    """Submit acquisition arrays and analysis stages with scheduler dependencies.

    Parameters
    ----------
    config : Path
        Experiment configuration locating the prepared output root.
    from_stage : Stage
        First stage to submit; preceding outputs must already be available.
    """
    root = Path(_load_config(config).paths.output_dir)
    configuration = OmegaConf.load(root / "config.yaml")
    manifest = f"jobs_{from_stage.value}.json"
    if (root / manifest).exists():
        raise FileExistsError(root / manifest)
    configure_logging(root / "workflow.log")
    stages = tuple(Stage)
    selected = stages[stages.index(from_stage) :]
    acquisitions = list(configuration.acquisitions)
    job_ids = {}
    previous = None
    for stage in selected:
        executor = submitit.AutoExecutor(**OmegaConf.to_container(configuration.workflow.executor))
        executor.update_parameters(**OmegaConf.to_container(configuration.workflow.stages[stage.value]))
        if previous is not None:
            executor.update_parameters(slurm_dependency=f"afterok:{previous}")
        if stage is Stage.REFERENCE:
            executor.update_parameters(slurm_array_parallelism=len(acquisitions))
            jobs = executor.map_array(_search, [configuration] * len(acquisitions), acquisitions)
            job = jobs[0]
        else:
            job = executor.submit(execute, configuration, stage)
        previous = str(job.job_id).split("_", maxsplit=1)[0]
        job_ids[stage.value] = previous
        (root / manifest).write_text(
            json.dumps({"selected_stages": list(selected), "job_ids": job_ids}, indent=2) + "\n"
        )
        logger.info("Submitted {} as SLURM job {}", stage.value, previous)


if __name__ == "__main__":
    # Keep Submitit workers importable when this module runs with -m.
    import_module("experiments.plasma.dda_pseudo_fdr").app()
