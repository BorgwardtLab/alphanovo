"""Select plasma predictions by their calibrated scores using reference DDA searches.

The existing plasma prediction CSVs identify the measured DDA mzML inputs. A
reference-only FragPipe search per acquisition supplies accepted spectrum labels. Shared
candidate selection sets a calibrated score cutoff for each acquisition and removes labelled
disagreements. A separate stage reads these saved predictions and extends the
human and contaminant FASTA with retained novel predictions for cohort DIA.
Each acquisition is then searched again against the extended FASTA, and a final
stage summarizes both searches for the DDA reassignment and ladder comparisons.
The shared DDA search runner prepares each acquisition and stages its spectra in the configured scratch directory.

Run from the repository root::

    uv run python -m experiments.plasma.dda_pseudo_fdr prepare
    uv run python -m experiments.plasma.dda_pseudo_fdr submit

``prepare`` validates inputs and writes the reference FASTA and resolved
configuration without submitting work. ``submit`` queues acquisition arrays
and CPU analysis stages with afterok dependencies.
Thresholds are written to ``selection/thresholds.csv`` under the output root.
"""

import json
from dataclasses import asdict
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli import candidate_selection, dda_search
from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta, load_reference_fasta
from alphanovo.cli.search import require_files, select_steps, submit_stages
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.provenance_common import load_config

CONFIG = Path(__file__).with_suffix(".yaml")
app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Sequential CPU stages of the plasma DDA comparison."""

    REFERENCE = "reference"
    SELECTION = "selection"
    FASTA = "fasta"
    EXTENDED = "extended"
    REPORT = "report"


# Searched FASTA of each per-acquisition search, relative to the output root.
SEARCH_FASTAS = {Stage.REFERENCE.value: "reference.fasta", Stage.EXTENDED.value: "selection/extended.fasta"}


def _load_config(path: Path) -> DictConfig:
    config = OmegaConf.create(load_config(path))
    config.paths.output_dir = str((here() / config.paths.output_dir).resolve())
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
    predictions = sorted(Path(configuration.predictions.directory).glob(configuration.predictions.pattern))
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


def _search(config: DictConfig, database: str, acquisition: str) -> None:
    root = Path(config.paths.output_dir)
    directory = root / database / acquisition
    directory.mkdir(parents=True, exist_ok=False)
    fasta = root / SEARCH_FASTAS[database]
    spectrum = next(Path(path) for path in config.paths.dda_files if Path(path).stem == acquisition)
    search_config = OmegaConf.merge(config, {"paths": {"output_dir": str(directory)}})
    prepared = dda_search.prepare_search_inputs(search_config, [spectrum], fasta)
    scratch_root = None if config.paths.scratch_root is None else Path(config.paths.scratch_root)
    dda_search.run_dda_search(prepared, scratch_root=scratch_root)


def _select(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    selection = {
        "paths": {"output_dir": str(root / "selection")},
        "acquisitions": config.acquisitions,
        "groups": {name: [name] for name in config.acquisitions},
        "psm_reports": [str(path) for path in dda_search.find_psm_reports(root / "reference")],
        "predicted_error": config.selection.predicted_error,
        "filtering": config.selection.filtering,
        "mass_equiv_max_substitutions": config.selection.mass_equiv_max_substitutions,
    }
    path = root / "selection.yaml"
    OmegaConf.save(OmegaConf.create(selection), path, resolve=True)
    candidate_selection.main(path)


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


def _report(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    directory = root / "reports"
    directory.mkdir(exist_ok=False)
    for database in SEARCH_FASTAS:
        dda_search.analyze_dda_reports(root / database, directory / f"{database}.txt")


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
    configuration.workflow.from_stage = from_stage.value
    steps = select_steps(configuration, tuple(Stage))
    calls = {
        Stage.REFERENCE: (_search, [(Stage.REFERENCE.value, name) for name in configuration.acquisitions]),
        Stage.SELECTION: (_select, ()),
        Stage.FASTA: (_extend, ()),
        Stage.EXTENDED: (_search, [(Stage.EXTENDED.value, name) for name in configuration.acquisitions]),
        Stage.REPORT: (_report, ()),
    }
    submit_stages(configuration, steps, calls, manifest)


if __name__ == "__main__":
    # Submitit pickles functions of a module run as __main__ by value, together with the open log
    # file; running the importable module's app makes it pickle them by reference.
    import_module("experiments.plasma.dda_pseudo_fdr").app()
