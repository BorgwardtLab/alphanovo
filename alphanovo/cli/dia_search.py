"""Reusable operations for AlphaNovo DIA search workflows."""

import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta

ALL_20_CUT = "--cut K*;R*;G*;A*;V*;L*;I*;P*;F*;W*;M*;S*;T*;C*;Y*;H*;D*;E*;N*;Q*"
CYSTEINYL_MODS = "--mod Cysteinyl;119.004099 --mod Cysteinyl@C;119.004099"


class DiaSearchStep(StrEnum):
    """Ordered DIA search workflow steps accepted by ``submit --skip-to``."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend-fasta"
    SPECLIB = "speclib"
    SEARCH = "search"
    ANALYSIS = "analysis"


SUBMIT_STEPS = (
    DiaSearchStep.INFERENCE,
    DiaSearchStep.EXTEND_FASTA,
    DiaSearchStep.SPECLIB,
    DiaSearchStep.SEARCH,
    DiaSearchStep.ANALYSIS,
)


@dataclass(slots=True)
class SlurmResources:
    """SLURM resource specification for a single job submission."""

    cpus: int = 1
    mem: str = "5GB"
    time_limit: str = "1:00:00"
    gres: str | None = None
    nodelist: str | None = None


STEP_RESOURCES: dict[DiaSearchStep, SlurmResources] = {
    DiaSearchStep.INFERENCE: SlurmResources(cpus=10, mem="120GB", time_limit="5:00:00", gres="gpu:1"),
    DiaSearchStep.EXTEND_FASTA: SlurmResources(cpus=1, mem="16GB", time_limit="0:30:00"),
    DiaSearchStep.SPECLIB: SlurmResources(cpus=4, mem="64GB", time_limit="6:00:00", gres="gpu:1"),
    DiaSearchStep.SEARCH: SlurmResources(cpus=1, mem="5GB", time_limit="14-00:00:00"),
    DiaSearchStep.ANALYSIS: SlurmResources(cpus=1, mem="16GB", time_limit="0:30:00"),
}


@dataclass(slots=True)
class DiaSearchConfig:
    """Configuration for one DIA search run.

    Parameters
    ----------
    checkpoint : pathlib.Path | None
        AlphaNovo checkpoint used for inference.
    reference_fasta : pathlib.Path
        Reference FASTA extended with novel predictions.
    hdf_dir : pathlib.Path | None
        Directory containing inference HDF inputs.
    predictions : list[str]
        Existing prediction CSV paths or glob patterns.
    output_dir : pathlib.Path
        Directory for all generated workflow artifacts.
    dia_files : pathlib.Path
        DIA-NN file-list CSV.
    diann_exe : pathlib.Path
        DIA-NN executable.
    diann_scripts_dir : pathlib.Path
        Directory containing the established DIA-NN shell orchestration scripts.
    nodelist_second : str | None
        Explicit SLURM nodelist for p.hpcl92 second-search jobs.
    """

    checkpoint: Path | None
    reference_fasta: Path
    hdf_dir: Path | None
    predictions: list[str]
    output_dir: Path
    dia_files: Path
    diann_exe: Path
    diann_scripts_dir: Path
    inference_overrides: list[str]
    min_score: float
    require_full_coverage: bool
    mass_equiv: bool
    hla_threshold: float
    binding_model: Path | None
    min_len: int
    max_len: int
    partition: str
    partition_gpu: str
    partition_second: str
    nodelist_second: str | None
    max_parallel: int


def _optional_path(value: str | None) -> Path | None:
    """Return ``Path(value)`` for a non-empty value, otherwise ``None``."""
    return Path(value) if value else None


def load_dia_search_config(path: Path) -> DiaSearchConfig:
    """Load a DIA search YAML configuration.

    Every key is read directly so a missing section or value raises ``KeyError``
    instead of silently falling back to a default. Optional paths
    (``checkpoint``, ``hdf_dir``, ``binding_model``) must still be present as
    keys but may be ``null``.

    Parameters
    ----------
    path : pathlib.Path
        YAML configuration file.

    Returns
    -------
    DiaSearchConfig
        Parsed workflow configuration.

    Raises
    ------
    KeyError
        If a required configuration section or value is missing.
    """
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    paths = raw["paths"]
    tools = raw["tools"]
    inference = raw["inference"]
    filtering = raw["filter"]
    speclib = raw["speclib"]
    slurm = raw["slurm"]
    return DiaSearchConfig(
        checkpoint=_optional_path(paths["checkpoint"]),
        reference_fasta=Path(paths["reference_fasta"]),
        hdf_dir=_optional_path(paths["hdf_dir"]),
        predictions=list(paths["predictions"]),
        output_dir=Path(paths["output_dir"]),
        dia_files=Path(paths["dia_files"]),
        diann_exe=Path(tools["diann_exe"]),
        diann_scripts_dir=Path(tools["diann_scripts_dir"]),
        inference_overrides=list(inference["hydra_overrides"]),
        min_score=float(filtering["min_score"]),
        require_full_coverage=bool(filtering["require_full_coverage"]),
        mass_equiv=bool(filtering["mass_equiv"]),
        hla_threshold=float(speclib["hla_threshold"]),
        binding_model=_optional_path(speclib["binding_model"]),
        min_len=int(speclib["min_len"]),
        max_len=int(speclib["max_len"]),
        partition=str(slurm["partition"]),
        partition_gpu=str(slurm["partition_gpu"]),
        partition_second=str(slurm["partition_second"]),
        nodelist_second=slurm.get("nodelist_second") or None,
        max_parallel=int(slurm["max_parallel"]),
    )


def extend_reference_fasta(config: DiaSearchConfig, prediction_patterns: Iterable[str] | None = None) -> Path:
    """Create the extended FASTA for a DIA search run.

    Parameters
    ----------
    config : DiaSearchConfig
        Workflow configuration containing prediction paths and filtering settings.
    prediction_patterns : Iterable[str] | None, optional
        Prediction CSV paths or glob patterns. Uses ``config.predictions`` when
        omitted.

    Returns
    -------
    pathlib.Path
        Generated extended FASTA path.
    """
    output_path = config.output_dir / "extended.fasta"
    config.output_dir.mkdir(parents=True, exist_ok=True)
    result = extend_fasta(
        config.predictions if prediction_patterns is None else prediction_patterns,
        config.reference_fasta,
        output_path,
        config.min_score,
        FilterOptions(
            use_anchor_bags=True,
            mass_equiv=config.mass_equiv,
            require_full_coverage=config.require_full_coverage,
        ),
    )
    logger.info("Wrote {} novel peptides to {}.", result.stats.appended, output_path)
    return output_path


def run_diann_search(config: DiaSearchConfig, *, skip_first_search: bool = False) -> Path:
    """Run the established DIA-NN orchestration scripts for an extended library.

    Parameters
    ----------
    config : DiaSearchConfig
        Workflow configuration.
    skip_first_search : bool
        Reuse first-pass quantification results when available.

    Returns
    -------
    pathlib.Path
        DIA-NN search output directory containing ``report.parquet``.
    """
    speclib = config.output_dir / "speclib.tsv"
    fasta = config.output_dir / "extended.fasta"
    for description, path in (
        ("spectral library", speclib),
        ("extended FASTA", fasta),
        ("DIA file list", config.dia_files),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if not config.diann_exe.is_file():
        raise FileNotFoundError(f"DIA-NN executable not found: {config.diann_exe}")
    orchestrator = config.diann_scripts_dir / "run_diann_from_filelist.sh"
    submit_helper = config.diann_scripts_dir / "submit_diann_jobs.sh"
    for path in (orchestrator, submit_helper):
        if not path.is_file():
            raise FileNotFoundError(f"DIA-NN helper not found: {path}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = config.output_dir / "diann.config"
    config_path.write_text(
        "\n".join(
            (
                f'INPUT_FILELIST_DIR="{config.output_dir}"',
                f'OUT_DIR="{config.output_dir}"',
                f'DIANN_EXE="{config.diann_exe}"',
                f'SPECLIB="{speclib}"',
                f'FASTA="{fasta}"',
                "mass_acc=0",
                "mass_acc_ms1=0",
                "scan_window=0",
                "reanalyse=yes",
                "gen_lib=yes",
                "use_quant=no",
                "min_pep_len=7",
                "max_pep_len=30",
                "min_pr_mz=300",
                "max_pr_mz=1800",
                "min_fr_mz=200",
                "max_fr_mz=1800",
                "min_pr_charge=1",
                "max_pr_charge=4",
                "missed_cleavages=1",
                f'custom_mods="{CYSTEINYL_MODS} {ALL_20_CUT}"',
                "full_unimod=no",
                "cpus_first_search=10",
                'mem_first_search="110GB"',
                'time_first_search="5:00:00"',
                "cpus_second_search=64",
                'mem_second_search="450GB"',
                'time_second_search="14-00:00:00"',
            )
        )
        + "\n",
        encoding="utf-8",
    )
    local_file_list = config.output_dir / config.dia_files.name
    shutil.copy2(config.dia_files, local_file_list)
    shutil.copy2(submit_helper, config.output_dir / submit_helper.name)
    command = [
        "bash",
        str(orchestrator),
        "--files",
        local_file_list.name,
        "--config",
        config_path.name,
        "--max_parallel",
        str(config.max_parallel),
        "--skip_first_search",
        "yes" if skip_first_search else "no",
        "--partition",
        config.partition_second,
    ]
    if config.nodelist_second:
        command.extend(("--nodelist", config.nodelist_second))
    logger.info("Running DIA-NN orchestrator: {}", shlex.join(command))
    subprocess.run(command, cwd=config.output_dir, check=True)  # noqa: S603
    search_dir = config.output_dir / f"search_{local_file_list.stem}_diann"
    report = search_dir / "report.parquet"
    if not report.is_file():
        raise FileNotFoundError(f"DIA-NN finished without a report: {report}")
    return search_dir


def analyze_diann_report(search_dir: Path, extended_fasta: Path, output_path: Path) -> None:
    """Write a concise 1% FDR DIA search summary.

    Parameters
    ----------
    search_dir : pathlib.Path
        DIA-NN output directory.
    extended_fasta : pathlib.Path
        FASTA containing AlphaNovo entries marked with ``alphanovo``.
    output_path : pathlib.Path
        Text report destination.
    """
    report_path = search_dir / "report.parquet"
    if not report_path.is_file():
        raise FileNotFoundError(f"DIA-NN report not found: {report_path}")
    frame = pq.read_table(report_path).to_pandas()
    fdr_column = "Q.Value" if "Q.Value" in frame.columns else "Global.Q.Value"
    required = {fdr_column, "Stripped.Sequence", "Protein.Ids"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"DIA-NN report is missing required columns: {', '.join(sorted(missing))}")
    accepted = frame[frame[fdr_column] <= 0.01]
    novel = accepted["Protein.Ids"].str.contains("alphanovo", case=False, na=False)
    fasta_entries = sum(1 for line in extended_fasta.read_text(encoding="utf-8").splitlines() if line.startswith(">"))
    novel_entries = sum(
        1
        for line in extended_fasta.read_text(encoding="utf-8").splitlines()
        if line.startswith(">") and "alphanovo" in line
    )
    novel_peptides = accepted.loc[novel, "Stripped.Sequence"].nunique()
    text = "\n".join(
        (
            "DIA Search Report",
            f"Search directory: {search_dir}",
            f"FASTA entries: {fasta_entries:,}",
            f"Novel FASTA entries: {novel_entries:,}",
            f"Accepted precursor-run rows (1% FDR): {len(accepted):,}",
            f"Accepted unique peptides: {accepted['Stripped.Sequence'].nunique():,}",
            f"Confirmed AlphaNovo peptides: {novel_peptides:,}",
            f"Confirmation rate: {novel_peptides / novel_entries * 100 if novel_entries else 0:.1f}%",
        )
    )
    output_path.write_text(text + "\n", encoding="utf-8")
    logger.info("Wrote DIA search report to {}.", output_path)


@dataclass(slots=True)
class _SubmitJob:
    name: str
    command: str
    partition: str
    resources: SlurmResources
    dependency: int | None = None
    array: str | None = None


def _submit_inference_job(config: DiaSearchConfig, submit: Callable[[_SubmitJob], int]) -> int:
    """Submit the AlphaNovo inference array and return its SLURM job ID."""
    if config.checkpoint is None or config.hdf_dir is None:
        raise ValueError("paths.checkpoint and paths.hdf_dir are required when submitting inference.")
    hdf_files = sorted(config.hdf_dir.glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {config.hdf_dir}")

    manifest = config.output_dir / "inference_manifest.txt"
    manifest.write_text("\n".join(str(path) for path in hdf_files) + "\n", encoding="utf-8")
    inference_command = shlex.join(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "scripts/inference.py",
            *config.inference_overrides,
            "inference.compute_metrics=false",
            "logs.wandb.enable=false",
            "logs.tb.enable=false",
            "logs.csv.enable=false",
            "logs.comet.enable=false",
            f"inference.model.checkpoint={config.checkpoint}",
            f"inference.output_path={config.output_dir / 'predictions'}",
        ]
    )
    inference_command = (
        f"mapfile -t HDF_FILES < {shlex.quote(str(manifest))}\n"
        'HDF_FILE="${HDF_FILES[$SLURM_ARRAY_TASK_ID-1]:-}"\n'
        'if [[ -z "$HDF_FILE" ]]; then echo "Missing HDF input" >&2; exit 1; fi\n'
        f'{inference_command} inference.peak_path="$HDF_FILE"'
    )
    return submit(
        _SubmitJob(
            name="alphanovo-inference",
            command=inference_command,
            partition=config.partition_gpu,
            resources=STEP_RESOURCES[DiaSearchStep.INFERENCE],
            array=f"1-{len(hdf_files)}%16",
        )
    )


@dataclass(slots=True)
class _SubmitSpec:
    step: DiaSearchStep
    key: str
    name: str
    command: str
    partition: str
    resources: SlurmResources


def _downstream_submit_specs(
    config_path: Path,
    config: DiaSearchConfig,
    skip_to: DiaSearchStep,
) -> tuple[_SubmitSpec, ...]:
    """Return ordered non-inference SLURM job specs."""
    command_prefix = "uv run --no-sync python scripts/dark/dia_search.py"
    inference_predictions = config.output_dir / "predictions" / "*_predictions.csv"
    prediction_args = (
        f" --predictions {shlex.quote(str(inference_predictions))}" if skip_to == DiaSearchStep.INFERENCE else ""
    )
    quoted_config = shlex.quote(str(config_path))
    return (
        _SubmitSpec(
            step=DiaSearchStep.EXTEND_FASTA,
            key="extend-fasta",
            name="extend-fasta",
            command=f"{command_prefix} extend-fasta --config {quoted_config}{prediction_args}",
            partition=config.partition,
            resources=STEP_RESOURCES[DiaSearchStep.EXTEND_FASTA],
        ),
        _SubmitSpec(
            step=DiaSearchStep.SPECLIB,
            key="speclib",
            name="generate-speclib",
            command=f"{command_prefix} generate-speclib --config {quoted_config}",
            partition=config.partition_gpu,
            resources=STEP_RESOURCES[DiaSearchStep.SPECLIB],
        ),
        _SubmitSpec(
            step=DiaSearchStep.SEARCH,
            key="search",
            name="diann-search",
            command=f"{command_prefix} search --config {quoted_config}",
            partition=config.partition,
            resources=STEP_RESOURCES[DiaSearchStep.SEARCH],
        ),
        _SubmitSpec(
            step=DiaSearchStep.ANALYSIS,
            key="analysis",
            name="dia-analysis",
            command=f"{command_prefix} analyze --config {quoted_config}",
            partition=config.partition,
            resources=STEP_RESOURCES[DiaSearchStep.ANALYSIS],
        ),
    )


def submit_dia_search_pipeline(
    config_path: Path,
    repository_root: Path,
    skip_to: DiaSearchStep = DiaSearchStep.INFERENCE,
) -> dict[str, int]:
    """Submit inference through DIA-NN analysis as dependent SLURM jobs.

    Parameters
    ----------
    config_path : pathlib.Path
        DIA search YAML configuration.
    repository_root : pathlib.Path
        Repository root used by submitted commands.
    skip_to : DiaSearchStep, optional
        First workflow step to submit. Earlier steps are skipped.

    Returns
    -------
    dict[str, int]
        Submitted SLURM job IDs by workflow step.

    Raises
    ------
    ValueError
        If inference-specific configuration is incomplete.
    """
    config = load_dia_search_config(config_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = config.output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    def submit(job: _SubmitJob) -> int:
        script = config.output_dir / f"run_{job.name}.sh"
        script.write_text(
            f"#!/bin/bash -l\nset -euo pipefail\ncd {shlex.quote(str(repository_root))}\n{job.command}\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        sbatch = [
            "sbatch",
            f"--job-name={job.name}",
            f"--partition={job.partition}",
            f"--cpus-per-task={job.resources.cpus}",
            f"--mem={job.resources.mem}",
            f"--time={job.resources.time_limit}",
            f"--output={logs_dir / f'{job.name}_%j.out'}",
        ]
        if job.resources.gres is not None:
            sbatch.append(f"--gres={job.resources.gres}")
        if job.resources.nodelist is not None:
            sbatch.append(f"--nodelist={job.resources.nodelist}")
        if job.dependency is not None:
            sbatch.append(f"--dependency=afterok:{job.dependency}")
        if job.array is not None:
            sbatch.append(f"--array={job.array}")
        sbatch.append(str(script))
        result = subprocess.run(sbatch, check=True, capture_output=True, text=True)  # noqa: S603
        match = re.search(r"Submitted batch job (\d+)", result.stdout)
        if match is None:
            raise RuntimeError(f"Could not parse sbatch output for {job.name}: {result.stdout}\n{result.stderr}")
        return int(match.group(1))

    job_ids: dict[str, int] = {}
    dependency: int | None = None
    start_index = SUBMIT_STEPS.index(skip_to)
    if skip_to == DiaSearchStep.INFERENCE:
        dependency = _submit_inference_job(config, submit)
        job_ids["inference"] = dependency

    for spec in _downstream_submit_specs(config_path, config, skip_to):
        if SUBMIT_STEPS.index(spec.step) < max(start_index, 1):
            continue
        dependency = submit(
            _SubmitJob(
                name=spec.name,
                command=spec.command,
                partition=spec.partition,
                resources=spec.resources,
                dependency=dependency,
            )
        )
        job_ids[spec.key] = dependency

    logger.info("Submitted DIA search jobs: {}", job_ids)
    return job_ids
