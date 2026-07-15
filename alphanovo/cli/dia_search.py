"""DIA search workflow using de novo-predicted spectral libraries."""

import csv
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import pyarrow.parquet as pq
import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta, resolve_prediction_paths

ALL_20_CUT = "K*,R*,G*,A*,V*,L*,I*,P*,F*,W*,M*,S*,T*,C*,Y*,H*,D*,E*,N*,Q*"
DIANN_VAR_MOD_VALUES = {
    "Oxidation@M": "UniMod:35,15.994915,M",
    "Acetyl@Protein_N-term": "UniMod:1,42.010565,*n",
}
DIANN_VERSION_PATTERN = re.compile(r"^DIA-NN\s+([0-9]+(?:\.[0-9]+){1,2})\b", re.MULTILINE)
EXPECTED_DIANN_VERSION_PREFIX = "2.3."


class SpecLibMode(StrEnum):
    """Spectral-library generation and DIA-NN digestion strategy."""

    HLA = "hla"
    TRYPTIC = "tryptic"


class DiaSearchStep(StrEnum):
    """Ordered stages in the DIA search workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SPECLIB = "speclib"
    FIRST_SEARCH = "first_search"
    SECOND_SEARCH = "second_search"
    ANALYSIS = "analysis"


class WorkflowConfigurationError(ValueError):
    """Base error for an invalid DIA search workflow configuration."""


class UnknownWorkflowStageError(WorkflowConfigurationError):
    """Error raised when the workflow references an unknown stage."""


class IncompleteWorkflowError(WorkflowConfigurationError):
    """Error raised when the workflow omits required stages."""


class InvalidWorkflowDependencyError(WorkflowConfigurationError):
    """Error raised when a stage has an invalid dependency."""


class CyclicWorkflowError(WorkflowConfigurationError):
    """Error raised when workflow dependencies contain a cycle."""


class ConflictingWorkflowSelectionError(WorkflowConfigurationError):
    """Error raised when incompatible workflow selectors are configured."""


@dataclass(frozen=True, slots=True)
class _WorkflowGraph:
    ordered_steps: tuple[DiaSearchStep, ...]
    dependencies: dict[DiaSearchStep, tuple[DiaSearchStep, ...]]


@dataclass(frozen=True, slots=True)
class _FromStageSelection:
    stage: DiaSearchStep


@dataclass(frozen=True, slots=True)
class _OnlyStageSelection:
    stage: DiaSearchStep


type _WorkflowSelection = _FromStageSelection | _OnlyStageSelection


def _parse_workflow_stage(value: object, context: str) -> DiaSearchStep:
    try:
        return DiaSearchStep(str(value))
    except ValueError as error:
        raise UnknownWorkflowStageError(f"Unknown DIA search stage for {context}: {value!s}") from error


def _configured_workflow_steps(config: DictConfig) -> tuple[DiaSearchStep, ...]:
    configured_steps = tuple(_parse_workflow_stage(name, "workflow.stages") for name in config.workflow.stages)

    expected_steps = set(DiaSearchStep)
    if set(configured_steps) != expected_steps:
        missing = sorted(step.value for step in expected_steps - set(configured_steps))
        raise IncompleteWorkflowError(
            f"Workflow config must define every DIA search stage; missing: {', '.join(missing)}"
        )
    return configured_steps


def _configured_workflow_dependencies(
    config: DictConfig,
    configured_steps: tuple[DiaSearchStep, ...],
) -> dict[DiaSearchStep, tuple[DiaSearchStep, ...]]:
    dependencies: dict[DiaSearchStep, tuple[DiaSearchStep, ...]] = {}

    for step in configured_steps:
        stage_dependencies = tuple(
            _parse_workflow_stage(name, f"workflow.stages.{step.value}.depends_on")
            for name in config.workflow.stages[step.value].depends_on
        )
        if step in stage_dependencies:
            raise InvalidWorkflowDependencyError(f"DIA search stage {step.value} cannot depend on itself.")
        dependencies[step] = stage_dependencies
    return dependencies


def _topological_order(
    configured_steps: tuple[DiaSearchStep, ...],
    dependencies: dict[DiaSearchStep, tuple[DiaSearchStep, ...]],
) -> tuple[DiaSearchStep, ...]:
    ordered: list[DiaSearchStep] = []
    remaining = list(configured_steps)
    while remaining:
        ready = next((step for step in remaining if all(parent in ordered for parent in dependencies[step])), None)
        if ready is None:
            cycle_stages = ", ".join(step.value for step in remaining)
            raise CyclicWorkflowError(f"DIA search workflow dependencies contain a cycle among: {cycle_stages}")
        ordered.append(ready)
        remaining.remove(ready)
    return tuple(ordered)


def _workflow_graph(config: DictConfig) -> _WorkflowGraph:
    configured_steps = _configured_workflow_steps(config)
    dependencies = _configured_workflow_dependencies(config, configured_steps)
    return _WorkflowGraph(
        ordered_steps=_topological_order(configured_steps, dependencies),
        dependencies=dependencies,
    )


def _workflow_selection(config: DictConfig) -> _WorkflowSelection:
    from_stage = _parse_workflow_stage(config.workflow.from_stage, "workflow.from_stage")
    configured_only_stage = config.workflow.only_stage
    if configured_only_stage is None:
        return _FromStageSelection(from_stage)

    only_stage = _parse_workflow_stage(configured_only_stage, "workflow.only_stage")
    if from_stage is not DiaSearchStep.INFERENCE:
        raise ConflictingWorkflowSelectionError(
            "workflow.from_stage and workflow.only_stage cannot both select non-default stages."
        )
    return _OnlyStageSelection(only_stage)


def _select_steps(
    graph: _WorkflowGraph,
    selection: _WorkflowSelection,
) -> tuple[DiaSearchStep, ...]:
    if isinstance(selection, _OnlyStageSelection):
        return (selection.stage,)

    selected = {selection.stage}
    for step in graph.ordered_steps:
        if any(parent in selected for parent in graph.dependencies[step]):
            selected.add(step)
    return tuple(step for step in graph.ordered_steps if step in selected)


def select_steps(
    config: DictConfig,
) -> tuple[DiaSearchStep, ...]:
    """Select stages for a full, downstream, or single-stage submission.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing the DIA search workflow graph.
    Returns
    -------
    tuple[DiaSearchStep, ...]
        Ordered selected stages.
    """
    graph = _workflow_graph(config)
    return _select_steps(graph, _workflow_selection(config))


def submitit_executor(
    launcher: DictConfig,
    dependencies: tuple[str, ...] = (),
) -> submitit.AutoExecutor:
    """Create an executor using Hydra Submitit's launcher translation.

    Parameters
    ----------
    launcher : omegaconf.DictConfig
        Hydra Submitit SLURM launcher configuration.
    dependencies : tuple[str, ...]
        Upstream SLURM job IDs that must all complete successfully.

    Returns
    -------
    submitit.AutoExecutor
        Configured SLURM executor.
    """
    raw = OmegaConf.to_container(launcher, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("A launcher config must be a mapping.")
    params = {key: value for key, value in raw.items() if key != "_target_" and value is not None}
    folder = str(params.pop("submitit_folder"))
    max_num_timeout = int(params.pop("max_num_timeout"))
    executor = submitit.AutoExecutor(
        cluster="slurm",
        folder=folder,
        slurm_max_num_timeout=max_num_timeout,
    )
    base_params = set(OmegaConf.structured(BaseQueueConf).keys())
    translated = {key if key in base_params else f"slurm_{key}": value for key, value in params.items()}
    if dependencies:
        translated["slurm_dependency"] = f"afterok:{':'.join(dependencies)}"
    executor.update_parameters(**translated)
    return executor


def diann_environment(config: DictConfig, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Build the DIA-NN process environment.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN process environment.
    environ : dict[str, str] | None
        Base environment. Uses the current process environment when omitted.

    Returns
    -------
    dict[str, str]
        Process environment including the configured .NET runtime.
    """
    environment = dict(os.environ if environ is None else environ)
    environment["LC_ALL"] = "C"
    if config.tools.dotnet_root is not None:
        root = str(config.tools.dotnet_root)
        environment["DOTNET_ROOT"] = root
        environment["PATH"] = os.pathsep.join((root, str(Path(root) / "tools"), environment.get("PATH", "")))
    return environment


def _diann_search_dir(config: DictConfig) -> Path:
    return Path(config.paths.output_dir) / f"search_{Path(config.paths.dia_files).stem}_diann"


def _diann_digest_args(config: DictConfig) -> list[str]:
    if config.speclib.mode == SpecLibMode.HLA:
        return ["--mod", "Cysteinyl,119.004099", "--mod", "Cysteinyl@C,119.004099", "--cut", ALL_20_CUT]
    arguments = [
        "--cut",
        "K*,R*",
        "--unimod4",
        "--met-excision",
        "--var-mods",
        str(config.speclib.max_var_mods),
    ]
    for modification in config.speclib.var_mods:
        arguments.extend(("--var-mod", DIANN_VAR_MOD_VALUES[str(modification)]))
    return arguments


def _diann_second_search_args(config: DictConfig) -> list[str]:
    arguments = []
    if config.diann.gen_lib:
        arguments.append("--gen-spec-lib")
    if config.diann.use_quant:
        arguments.append("--use-quant")
    if config.diann.reanalyse:
        arguments.append("--reanalyse")
    return arguments


def build_diann_command(config: DictConfig, stage: DiaSearchStep, raw_files: list[Path]) -> list[str]:
    """Build a DIA-NN command for one first-pass task or the second pass.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.
    stage : DiaSearchStep
        ``first_search`` or ``second_search``.
    raw_files : list[pathlib.Path]
        One file for first search or all files for second search.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    if stage not in {DiaSearchStep.FIRST_SEARCH, DiaSearchStep.SECOND_SEARCH}:
        raise ValueError(f"DIA-NN command cannot run workflow stage {stage}.")
    if not raw_files or (stage is DiaSearchStep.FIRST_SEARCH and len(raw_files) != 1):
        raise ValueError("First search requires one DIA file; second search requires at least one DIA file.")

    search_dir = _diann_search_dir(config)
    first_search = stage is DiaSearchStep.FIRST_SEARCH
    output = search_dir / (f"{raw_files[0].name}.tsv" if first_search else "report.tsv")
    output_library = search_dir / (f"{raw_files[0].name}.lib.tsv" if first_search else "report_lib.tsv")
    command = [
        str(config.tools.diann_exe),
        "--qvalue",
        "0.01",
        "--threads",
        str(config.workflow.stages[stage.value].launcher.cpus_per_task),
        "--verbose",
        "1",
        "--relaxed-prot-inf",
        "--matrices",
        "--out",
        str(output),
        "--temp",
        str(search_dir),
        "--out-lib",
        str(output_library),
        "--lib",
        str(Path(config.paths.output_dir) / "speclib.tsv"),
    ]
    for flag, value in (
        ("--mass-acc", config.diann.mass_acc),
        ("--mass-acc-ms1", config.diann.mass_acc_ms1),
        ("--window", config.diann.scan_window),
    ):
        if float(value) != 0:
            command.extend((flag, str(value)))
    command.extend(
        (
            "--min-pep-len",
            str(config.diann.min_pep_len),
            "--max-pep-len",
            str(config.diann.max_pep_len),
            "--min-pr-mz",
            str(config.diann.min_pr_mz),
            "--max-pr-mz",
            str(config.diann.max_pr_mz),
            "--min-fr-mz",
            str(config.diann.min_fr_mz),
            "--max-fr-mz",
            str(config.diann.max_fr_mz),
            "--min-pr-charge",
            str(config.diann.min_pr_charge),
            "--max-pr-charge",
            str(config.diann.max_pr_charge),
            "--missed-cleavages",
            str(config.speclib.missed_cleavages),
        )
    )
    if config.diann.full_unimod:
        command.append("--full-unimod")
    command.extend(_diann_digest_args(config))
    if not first_search:
        command.extend(_diann_second_search_args(config))
    command.extend(("--reannotate", "--fasta", str(Path(config.paths.output_dir) / "extended.fasta")))
    for raw_file in raw_files:
        command.extend(("--f", str(raw_file)))
    return command


def _read_diann_version(diann_exe: Path) -> str:
    try:
        result = subprocess.run(  # noqa: S603
            [str(diann_exe), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timed out while reading the DIA-NN version from {diann_exe}.") from error
    match = DIANN_VERSION_PATTERN.search(f"{result.stdout}\n{result.stderr}")
    if match is None:
        raise RuntimeError(f"Could not determine DIA-NN version from {diann_exe}.")
    return match.group(1)


def _assert_supported_diann_version(diann_exe: Path) -> None:
    version = _read_diann_version(diann_exe)
    if not version.startswith(EXPECTED_DIANN_VERSION_PREFIX):
        raise ValueError(f"DIA-NN 2.3.x is required, but {diann_exe} reports {version}.")


def inference_inputs(config: DictConfig) -> list[Path]:
    """Return configured HDF files for the inference array.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing the inference input directory.

    Returns
    -------
    list[pathlib.Path]
        Sorted HDF inputs.
    """
    if config.paths.hdf_dir is None:
        raise ValueError("paths.hdf_dir is required when inference is selected.")
    hdf_files = sorted(Path(config.paths.hdf_dir).glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {config.paths.hdf_dir}")
    return hdf_files


def read_dia_files(config: DictConfig) -> list[Path]:
    """Read DIA paths from the second column of the configured CSV file.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing the DIA input file list.

    Returns
    -------
    list[pathlib.Path]
        DIA input paths in file-list order.
    """
    with Path(config.paths.dia_files).open(newline="", encoding="utf-8") as handle:
        rows = csv.reader(handle)
        next(rows, None)
        files = [Path(row[1]) for row in rows if len(row) > 1 and row[1]]
    if not files:
        raise ValueError(f"No DIA files found in {config.paths.dia_files}")
    return files


def _static_inputs(
    config: DictConfig, steps: tuple[DiaSearchStep, ...]
) -> tuple[list[tuple[str, Path]], list[Path], list[Path]]:
    static_paths: list[tuple[str, Path]] = []
    hdf_files: list[Path] = []
    if DiaSearchStep.INFERENCE in steps:
        if config.paths.checkpoint is None:
            raise ValueError("paths.checkpoint is required when inference is selected.")
        static_paths.append(("checkpoint", Path(config.paths.checkpoint)))
        hdf_files = inference_inputs(config)
        static_paths.extend(("HDF input", hdf_file) for hdf_file in hdf_files)
    if DiaSearchStep.EXTEND_FASTA in steps:
        static_paths.append(("reference FASTA", Path(config.paths.reference_fasta)))
    if DiaSearchStep.SPECLIB in steps and config.speclib.binding_model is not None:
        static_paths.append(("binding model", Path(config.speclib.binding_model)))
    raw_files: list[Path] = []
    if any(step in steps for step in (DiaSearchStep.FIRST_SEARCH, DiaSearchStep.SECOND_SEARCH)):
        if config.speclib.mode == SpecLibMode.TRYPTIC:
            unsupported = sorted(set(map(str, config.speclib.var_mods)) - DIANN_VAR_MOD_VALUES.keys())
            if unsupported:
                raise ValueError(f"Unsupported DIA-NN variable modifications: {', '.join(unsupported)}")
        static_paths.extend(
            (
                ("DIA file list", Path(config.paths.dia_files)),
                ("DIA-NN executable", Path(config.tools.diann_exe)),
            )
        )
        raw_files = read_dia_files(config)
        duplicates = sorted(
            name for name, count in Counter(raw_file.name for raw_file in raw_files).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"DIA input basenames must be unique: {', '.join(duplicates)}")
        static_paths.extend(("DIA input", raw_file) for raw_file in raw_files)
    return static_paths, hdf_files, raw_files


def _restart_inputs(config: DictConfig, first: DiaSearchStep, raw_files: list[Path]) -> tuple[tuple[str, Path], ...]:
    output_dir = Path(config.paths.output_dir)
    if first is DiaSearchStep.EXTEND_FASTA:
        return tuple(("prediction CSV", path) for path in resolve_prediction_paths(config.paths.predictions))
    if first is DiaSearchStep.SPECLIB:
        return (("extended FASTA", output_dir / "extended.fasta"),)
    if first is DiaSearchStep.FIRST_SEARCH:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("spectral library", output_dir / "speclib.tsv"),
        )
    if first is DiaSearchStep.SECOND_SEARCH:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("spectral library", output_dir / "speclib.tsv"),
            *(("first-search output", _diann_search_dir(config) / f"{raw_file.name}.tsv") for raw_file in raw_files),
        )
    if first is DiaSearchStep.ANALYSIS:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("DIA-NN report", _diann_search_dir(config) / "report.parquet"),
        )
    return ()


def validate_selected_steps(config: DictConfig, steps: tuple[DiaSearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Validate inputs and return files used to construct array jobs.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the selected DIA search stages.
    steps : tuple[DiaSearchStep, ...]
        Ordered stages selected for submission.

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        HDF inputs and DIA inputs discovered during preflight.
    """
    static_inputs, hdf_files, raw_files = _static_inputs(config, steps)
    for description, path in static_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if raw_files:
        _assert_supported_diann_version(Path(config.tools.diann_exe))

    restart_inputs = _restart_inputs(config, steps[0], raw_files)
    if steps[0] is DiaSearchStep.EXTEND_FASTA and not restart_inputs:
        raise FileNotFoundError("No prediction CSV files matched paths.predictions.")
    for description, path in restart_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")
    return hdf_files, raw_files


def _run_inference_job(config: DictConfig, repository_root: Path, hdf_file: Path) -> None:
    """Run one AlphaNovo inference input inside a Submitit array task."""
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "scripts/inference.py",
        *config.inference.hydra_overrides,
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


def _run_extend_fasta_job(config: DictConfig, repository_root: Path) -> None:
    """Create the configured extended FASTA."""
    output_path = Path(config.paths.output_dir) / "extended.fasta"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = extend_fasta(
        config.paths.predictions,
        Path(config.paths.reference_fasta),
        output_path,
        float(config.filter.min_score),
        FilterOptions(
            use_anchor_bags=True,
            mass_equiv=bool(config.filter.mass_equiv),
            require_full_coverage=bool(config.filter.require_full_coverage),
        ),
    )
    logger.info("Wrote {} novel peptides to {}.", result.stats.appended, output_path)


def _run_speclib_job(config: DictConfig, repository_root: Path) -> None:
    """Run the PEP 723 spectral-library generator."""
    script = repository_root / "scripts" / "dia_search" / "generate_speclib.py"
    command = [
        "uv",
        "run",
        "--script",
        str(script),
        "--fasta",
        str(Path(config.paths.output_dir) / "extended.fasta"),
        "--output-dir",
        str(config.paths.output_dir),
        "--output-name",
        "speclib.tsv",
        "--mode",
        str(config.speclib.mode),
        "--hla-threshold",
        str(config.speclib.hla_threshold),
        "--missed-cleavages",
        str(config.speclib.missed_cleavages),
        "--var-mods",
        ",".join(config.speclib.var_mods),
        "--max-var-mods",
        str(config.speclib.max_var_mods),
        "--min-len",
        str(config.speclib.min_len),
        "--max-len",
        str(config.speclib.max_len),
        "--charge-min",
        str(config.speclib.charge_min),
        "--charge-max",
        str(config.speclib.charge_max),
    ]
    if config.speclib.binding_model is not None:
        command.extend(("--binding-model", str(config.speclib.binding_model)))
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    subprocess.run(command, cwd=repository_root, check=True, env=environment)  # noqa: S603


def _run_first_search_job(config: DictConfig, raw_file: Path) -> None:
    """Run one DIA-NN first-search task."""
    _diann_search_dir(config).mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603
        build_diann_command(config, DiaSearchStep.FIRST_SEARCH, [raw_file]),
        check=True,
        env=diann_environment(config),
    )


def _run_second_search_job(config: DictConfig, repository_root: Path, raw_files: list[Path]) -> None:
    """Run the DIA-NN second search over all configured files."""
    _diann_search_dir(config).mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603
        build_diann_command(config, DiaSearchStep.SECOND_SEARCH, raw_files),
        check=True,
        env=diann_environment(config),
    )


def analyze_diann_report(search_dir: Path, extended_fasta: Path, output_path: Path) -> None:
    """Write a concise 1% FDR DIA search summary.

    Parameters
    ----------
    search_dir : pathlib.Path
        DIA-NN output directory containing ``report.parquet``.
    extended_fasta : pathlib.Path
        FASTA containing reference and AlphaNovo entries.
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
    fasta_lines = extended_fasta.read_text(encoding="utf-8").splitlines()
    fasta_entries = sum(line.startswith(">") for line in fasta_lines)
    novel_entries = sum(line.startswith(">") and "alphanovo" in line for line in fasta_lines)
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


def _run_analysis_job(config: DictConfig, repository_root: Path) -> None:
    """Write the DIA search report."""
    output_dir = Path(config.paths.output_dir)
    analyze_diann_report(
        _diann_search_dir(config),
        output_dir / "extended.fasta",
        output_dir / "dia_search_report.txt",
    )


SCALAR_STAGE_RUNNERS = {
    DiaSearchStep.EXTEND_FASTA: _run_extend_fasta_job,
    DiaSearchStep.SPECLIB: _run_speclib_job,
    DiaSearchStep.ANALYSIS: _run_analysis_job,
}


def _base_job_id(job: submitit.Job) -> str:
    return str(job.job_id).split("_", maxsplit=1)[0]


def _array_job_id(jobs: list[submitit.Job], step: DiaSearchStep) -> str:
    if not jobs:
        raise RuntimeError(f"No {step.value} jobs were submitted.")
    return _base_job_id(jobs[0])


def _write_submission_manifest(
    config: DictConfig,
    steps: tuple[DiaSearchStep, ...],
    job_ids: dict[str, str],
    status: str,
) -> Path:
    output_dir = Path(config.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "dia_search_submission.json"
    temporary_path = output_dir / f".{path.name}.{uuid4().hex}.tmp"
    payload = {
        "status": status,
        "selected_stages": [step.value for step in steps],
        "job_ids": job_ids,
    }
    try:
        temporary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def submit_dia_search_pipeline(config: DictConfig, repository_root: Path) -> dict[str, str]:
    """Submit selected DIA search stages as a heterogeneous Submitit graph.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA search workflow.
    repository_root : pathlib.Path
        Repository root used as the working directory for project entry points.

    Returns
    -------
    dict[str, str]
        Selected stage names mapped to their SLURM job IDs.
    """
    graph = _workflow_graph(config)
    steps = _select_steps(graph, _workflow_selection(config))
    hdf_files, raw_files = validate_selected_steps(config, steps)
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if DiaSearchStep.INFERENCE in steps:
        resolved.paths.predictions = [str(Path(resolved.paths.output_dir) / "predictions" / "*_predictions.csv")]

    job_ids: dict[str, str] = {}
    selected = set(steps)
    manifest_path = _write_submission_manifest(resolved, steps, job_ids, "submitting")
    try:
        for step in steps:
            dependency_ids = tuple(job_ids[parent.value] for parent in graph.dependencies[step] if parent in selected)
            executor = submitit_executor(resolved.workflow.stages[step.value].launcher, dependency_ids)
            if step is DiaSearchStep.INFERENCE:
                jobs = executor.map_array(
                    _run_inference_job,
                    [resolved] * len(hdf_files),
                    [repository_root] * len(hdf_files),
                    hdf_files,
                )
                job_id = _array_job_id(jobs, step)
            elif step is DiaSearchStep.FIRST_SEARCH:
                jobs = executor.map_array(_run_first_search_job, [resolved] * len(raw_files), raw_files)
                job_id = _array_job_id(jobs, step)
            elif step is DiaSearchStep.SECOND_SEARCH:
                job_id = _base_job_id(executor.submit(_run_second_search_job, resolved, repository_root, raw_files))
            else:
                job_id = _base_job_id(executor.submit(SCALAR_STAGE_RUNNERS[step], resolved, repository_root))
            job_ids[step.value] = job_id
            _write_submission_manifest(resolved, steps, job_ids, "submitting")
            logger.info("Submitted {} as SLURM job {}.", step.value, job_id)
    except Exception:
        status = "partial" if job_ids else "failed"
        _write_submission_manifest(resolved, steps, job_ids, status)
        logger.exception("DIA search submission stopped with status {}; manifest: {}.", status, manifest_path)
        raise
    _write_submission_manifest(resolved, steps, job_ids, "submitted")
    logger.info("Wrote DIA search submission manifest to {}.", manifest_path)
    return job_ids
