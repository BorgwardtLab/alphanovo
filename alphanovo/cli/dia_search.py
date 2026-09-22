"""DIA search workflow using de novo-predicted spectral libraries."""

import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from loguru import logger
from omegaconf import DictConfig, ListConfig, OmegaConf

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta, resolve_prediction_paths
from alphanovo.utils.dia_report import read_diann_report

ALL_20_CUT = "K*,R*,G*,A*,V*,L*,I*,P*,F*,W*,M*,S*,T*,C*,Y*,H*,D*,E*,N*,Q*"
DIANN_VAR_MOD_VALUES = {
    "Oxidation@M": "UniMod:35,15.994915,M",
    "Acetyl@Protein_N-term": "UniMod:1,42.010565,*n",
}
DIANN_VERSION_PATTERN = re.compile(r"^DIA-NN\s+([0-9]+(?:\.[0-9]+){1,2})\b", re.MULTILINE)
DOTNET_VERSION_PATTERN = re.compile(
    (
        r"^(?P<major>[0-9]+)\.(?P<minor>[0-9]+)\.(?P<patch>[0-9]+)"
        r"(?P<prerelease>-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
    ),
    re.MULTILINE,
)
EXPECTED_DIANN_VERSION_PREFIX = "2.3."
MINIMUM_DOTNET_VERSION = (8, 0, 407)
_DIANN_VERSION_CACHE: dict[Path, str] = {}


class SpecLibMode(StrEnum):
    """Spectral-library generation and DIA-NN digestion strategy."""

    HLA = "hla"
    TRYPTIC = "tryptic"


class DiaSearchStep(StrEnum):
    """Ordered stages in the DIA search workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SPECLIB = "speclib"
    SEARCH = "search"
    ANALYSIS = "analysis"


DIA_SEARCH_STEPS = tuple(DiaSearchStep)


def _parse_workflow_stage(value: object, context: str) -> DiaSearchStep:
    try:
        return DiaSearchStep(str(value))
    except ValueError as error:
        raise ValueError(f"Unknown DIA search stage for {context}: {value!s}") from error


def select_steps(config: DictConfig) -> tuple[DiaSearchStep, ...]:
    """Select stages from the fixed DIA search pipeline.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing the workflow selectors.

    Returns
    -------
    tuple[DiaSearchStep, ...]
        Ordered selected stages.
    """
    from_stage = _parse_workflow_stage(config.workflow.from_stage, "workflow.from_stage")
    configured_only_stage = config.workflow.only_stage
    if configured_only_stage is not None:
        if from_stage is not DiaSearchStep.INFERENCE:
            raise ValueError("workflow.from_stage and workflow.only_stage cannot both select non-default stages.")
        return (_parse_workflow_stage(configured_only_stage, "workflow.only_stage"),)

    return DIA_SEARCH_STEPS[DIA_SEARCH_STEPS.index(from_stage) :]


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
    environment["LANG"] = "C"
    temp_root = Path(environment.get("TMPDIR") or tempfile.gettempdir())
    cli_home = temp_root / f"alphanovo-dotnet-{os.getuid()}"
    try:
        cli_home.mkdir(mode=0o700, exist_ok=True)
        if not cli_home.is_dir() or cli_home.stat().st_uid != os.getuid():
            raise RuntimeError(f".NET CLI home is not a private user directory: {cli_home}")
        cli_home.chmod(0o700)
    except OSError as error:
        raise RuntimeError(f"Could not prepare private .NET CLI home at {cli_home}.") from error
    if not os.access(cli_home, os.W_OK | os.X_OK):
        raise RuntimeError(f".NET CLI home is not writable: {cli_home}")
    environment["DOTNET_CLI_HOME"] = str(cli_home)
    environment["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1"
    environment["DOTNET_NOLOGO"] = "1"
    environment["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    if config.tools.dotnet_root is not None:
        root = str(config.tools.dotnet_root)
        environment["DOTNET_ROOT"] = root
        environment["PATH"] = os.pathsep.join((root, str(Path(root) / "tools"), environment.get("PATH", "")))
    return environment


def _dia_manifest_path(config: DictConfig) -> Path | None:
    source = config.paths.dia_files
    return None if isinstance(source, (list, ListConfig)) else Path(source)


def _diann_search_dir(config: DictConfig) -> Path:
    name = config.paths.dia_name
    if name is None:
        manifest = _dia_manifest_path(config)
        if manifest is None:
            raise ValueError("paths.dia_name is required when paths.dia_files is a direct list.")
        name = manifest.stem
    return Path(config.paths.output_dir) / f"search_{name}_diann"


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


def _diann_search_args(config: DictConfig) -> list[str]:
    arguments = []
    if config.diann.gen_lib:
        arguments.append("--gen-spec-lib")
    if config.diann.use_quant:
        arguments.append("--use-quant")
    if config.diann.reanalyse:
        arguments.append("--reanalyse")
    return arguments


def diann_threads() -> int:
    """Count the hardware threads the search may actually run on.

    SLURM allocates whole cores under ``CR_CORE_MEMORY``, so a 64-core allocation on a
    node with two threads per core exposes 128 hardware threads. The search runs under
    ``srun``, which binds a step to one thread per core unless the launcher exports
    ``SLURM_CPU_BIND=none`` (see the search ``setup`` in ``config/dia_search.yaml``);
    that export is load-bearing, and without it this mask collapses to the core count.
    Reading the mask rather than deriving from ``cpus_per_task`` keeps DIA-NN sized to
    the real allocation on any node topology, and cannot drift when the launcher changes.

    Returns
    -------
    int
        DIA-NN thread count.

    Example
    -------
    >>> # xdoctest: +REQUIRES(LINUX)
    >>> import os
    >>> from alphanovo.cli.dia_search import diann_threads
    >>> diann_threads() == len(os.sched_getaffinity(0))
    True
    """
    return len(os.sched_getaffinity(0))


def build_diann_command(
    config: DictConfig,
    raw_files: list[Path],
    temp_dir: Path | None = None,
) -> list[str]:
    """Build the DIA-NN search command.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.
    raw_files : list[pathlib.Path]
        DIA files to search.
    temp_dir : pathlib.Path | None
        Temporary directory override. Uses the search output directory when omitted.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    if not raw_files:
        raise ValueError("DIA-NN search requires at least one DIA file.")

    search_dir = _diann_search_dir(config)
    command = [
        str(config.tools.diann_exe),
        "--qvalue",
        str(config.diann.qvalue),
        "--threads",
        str(diann_threads()),
        "--verbose",
        "1",
        "--relaxed-prot-inf",
        "--matrices",
        "--out",
        str(search_dir / "report.tsv"),
        "--temp",
        str(search_dir if temp_dir is None else temp_dir),
        "--out-lib",
        str(search_dir / "report_lib.tsv"),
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
    command.extend(_diann_search_args(config))
    command.extend(("--reannotate", "--fasta", str(Path(config.paths.output_dir) / "extended.fasta")))
    for raw_file in raw_files:
        command.extend(("--f", str(raw_file)))
    return command


def _read_diann_version(config: DictConfig) -> str:
    diann_exe = Path(config.tools.diann_exe)
    cached = _DIANN_VERSION_CACHE.get(diann_exe)
    if cached is not None:
        return cached
    try:
        result = subprocess.run(  # noqa: S603
            [str(diann_exe), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env=diann_environment(config),
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timed out while reading the DIA-NN version from {diann_exe}.") from error
    match = DIANN_VERSION_PATTERN.search(f"{result.stdout}\n{result.stderr}")
    if match is None:
        raise RuntimeError(f"Could not determine DIA-NN version from {diann_exe}.")
    version = match.group(1)
    _DIANN_VERSION_CACHE[diann_exe] = version
    return version


def _assert_supported_diann_version(config: DictConfig) -> None:
    diann_exe = Path(config.tools.diann_exe)
    version = _read_diann_version(config)
    if not version.startswith(EXPECTED_DIANN_VERSION_PREFIX):
        raise ValueError(f"DIA-NN 2.3.x is required, but {diann_exe} reports {version}.")


def _resolve_dotnet_executable(config: DictConfig, environment: dict[str, str]) -> Path:
    if config.tools.dotnet_root is None:
        resolved = shutil.which("dotnet", path=environment.get("PATH"))
        if resolved is None:
            raise FileNotFoundError("Missing or inaccessible .NET executable on PATH: dotnet")
        executable = Path(resolved)
    else:
        executable = Path(config.tools.dotnet_root) / "dotnet"

    try:
        accessible = executable.is_file() and os.access(executable, os.X_OK)
    except OSError as error:
        raise FileNotFoundError(f"Missing or inaccessible .NET executable: {executable}") from error
    if not accessible:
        raise FileNotFoundError(f"Missing or inaccessible .NET executable: {executable}")
    return executable


def _read_dotnet_sdk_version(
    executable: Path,
    environment: dict[str, str],
) -> tuple[tuple[int, int, int], str, bool]:
    try:
        result = subprocess.run(  # noqa: S603
            [str(executable), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env=environment,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timed out while reading the .NET SDK version from {executable}.") from error
    except OSError as error:
        raise RuntimeError(f"Could not execute .NET runtime at {executable}.") from error
    output = f"{result.stdout}\n{result.stderr}".strip()
    if result.returncode != 0:
        raise RuntimeError(f".NET version command failed for {executable} with exit code {result.returncode}: {output}")
    match = DOTNET_VERSION_PATTERN.search(output)
    if match is None:
        raise RuntimeError(f"Could not determine the .NET SDK version from {executable}: {output}")
    version = (int(match["major"]), int(match["minor"]), int(match["patch"]))
    reported = match.group(0)
    return version, reported, match["prerelease"] is not None


def validate_dotnet_runtime(config: DictConfig) -> Path:
    """Validate the .NET SDK used by DIA-NN for Thermo RAW input.

    Parameters
    ----------
    config : omegaconf.DictConfig
        DIA search configuration containing ``tools.dotnet_root``.

    Returns
    -------
    pathlib.Path
        Resolved .NET executable.

    Raises
    ------
    FileNotFoundError
        If the configured executable is missing, inaccessible, or not executable.
    RuntimeError
        If the version command fails or does not report a semantic version.
    ValueError
        If the installed SDK is prerelease or older than 8.0.407.
    """
    environment = diann_environment(config)
    executable = _resolve_dotnet_executable(config, environment)
    version, reported, prerelease = _read_dotnet_sdk_version(executable, environment)
    minimum = ".".join(map(str, MINIMUM_DOTNET_VERSION))
    if prerelease:
        raise ValueError(f"A stable .NET SDK >={minimum} is required, but {executable} reports {reported}.")
    if version < MINIMUM_DOTNET_VERSION:
        raise ValueError(f".NET SDK >={minimum} is required, but {executable} reports {reported}.")
    return executable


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
    """Read DIA paths from a direct list or the configured CSV file.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration containing direct DIA paths or a CSV input manifest.

    Returns
    -------
    list[pathlib.Path]
        DIA input paths in file-list order.
    """
    manifest = _dia_manifest_path(config)
    if manifest is None:
        files = [Path(path) for path in config.paths.dia_files if path]
    else:
        with manifest.open(newline="", encoding="utf-8") as handle:
            rows = csv.reader(handle)
            next(rows, None)
            files = [Path(row[1]) for row in rows if len(row) > 1 and row[1]]
    if not files:
        raise ValueError(f"No DIA files found in {config.paths.dia_files}")
    return files


def _reference_fasta_paths(config: DictConfig) -> list[Path]:
    if not config.paths.reference_fastas:
        raise ValueError("paths.reference_fastas must contain at least one reference FASTA.")
    return [Path(path) for path in config.paths.reference_fastas]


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
        static_paths.extend(("reference FASTA", path) for path in _reference_fasta_paths(config))
    if DiaSearchStep.SPECLIB in steps and config.speclib.binding_model is not None:
        static_paths.append(("binding model", Path(config.speclib.binding_model)))
    raw_files: list[Path] = []
    if DiaSearchStep.SEARCH in steps:
        if config.speclib.mode == SpecLibMode.TRYPTIC:
            unsupported = sorted(set(map(str, config.speclib.var_mods)) - DIANN_VAR_MOD_VALUES.keys())
            if unsupported:
                raise ValueError(f"Unsupported DIA-NN variable modifications: {', '.join(unsupported)}")
        manifest = _dia_manifest_path(config)
        if manifest is not None:
            static_paths.append(("DIA file list", manifest))
        static_paths.append(("DIA-NN executable", Path(config.tools.diann_exe)))
        raw_files = read_dia_files(config)
        duplicates = sorted(
            name for name, count in Counter(raw_file.name for raw_file in raw_files).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"DIA input basenames must be unique: {', '.join(duplicates)}")
        static_paths.extend(("DIA input", raw_file) for raw_file in raw_files)
    return static_paths, hdf_files, raw_files


def _restart_inputs(config: DictConfig, first: DiaSearchStep) -> tuple[tuple[str, Path], ...]:
    output_dir = Path(config.paths.output_dir)
    if first is DiaSearchStep.EXTEND_FASTA:
        return tuple(("prediction CSV", path) for path in resolve_prediction_paths(config.paths.predictions))
    if first is DiaSearchStep.SPECLIB:
        return (("extended FASTA", output_dir / "extended.fasta"),)
    if first is DiaSearchStep.SEARCH:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("spectral library", output_dir / "speclib.tsv"),
        )
    if first is DiaSearchStep.ANALYSIS:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("DIA-NN report", _diann_search_dir(config) / "report.parquet"),
        )
    return ()


def validate_static_inputs(config: DictConfig, steps: tuple[DiaSearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Validate inputs that are not produced by an earlier selected stage.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the selected DIA search stages.
    steps : tuple[DiaSearchStep, ...]
        Ordered stages selected for submission.

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        HDF inputs and DIA inputs discovered during static preflight.
    """
    static_inputs, hdf_files, raw_files = _static_inputs(config, steps)
    for description, path in static_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if raw_files:
        _assert_supported_diann_version(config)
        validate_dotnet_runtime(config)

    return hdf_files, raw_files


def validate_selected_steps(config: DictConfig, steps: tuple[DiaSearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Validate all inputs and return files used to construct array jobs.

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
    hdf_files, raw_files = validate_static_inputs(config, steps)

    restart_inputs = _restart_inputs(config, steps[0])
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
        _reference_fasta_paths(config),
        output_path,
        FilterOptions(
            score_min=float(config.filter.min_score),
            use_anchor_bags=True,
            use_mass_equiv=bool(config.filter.mass_equiv),
            require_full_coverage=bool(config.filter.require_full_coverage),
        ),
    )
    logger.info("Wrote {} novel peptides to {}.", result.stats.appended, output_path)


def _run_speclib_job(config: DictConfig, repository_root: Path) -> None:
    """Generate a library with reference-only digestion and intact AlphaNovo additions."""
    script = repository_root / "scripts" / "dia_search" / "generate_speclib.py"
    command = [
        "uv",
        "run",
        "--python",
        "3.11",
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


def _run_search_job(config: DictConfig, raw_files: list[Path]) -> None:
    """Run the DIA-NN search over all configured files."""
    search_dir = _diann_search_dir(config)
    if search_dir.exists():
        raise FileExistsError(f"DIA-NN search output directory already exists: {search_dir}")
    search_dir.mkdir(parents=True)
    subprocess.run(  # noqa: S603
        build_diann_command(config, raw_files),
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
    frame, fdr_column = read_diann_report(report_path, {"Stripped.Sequence", "Protein.Ids"})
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
    """Submit selected DIA search stages as a heterogeneous Submitit chain.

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
    steps = select_steps(config)
    hdf_files, raw_files = validate_selected_steps(config, steps)
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if DiaSearchStep.INFERENCE in steps:
        resolved.paths.predictions = [str(Path(resolved.paths.output_dir) / "predictions" / "*_predictions.csv")]

    job_ids: dict[str, str] = {}
    previous_job_id: str | None = None
    manifest_path = _write_submission_manifest(resolved, steps, job_ids, "submitting")
    try:
        for step in steps:
            dependency_ids = () if previous_job_id is None else (previous_job_id,)
            executor = submitit_executor(resolved.workflow.stages[step.value].launcher, dependency_ids)
            if step is DiaSearchStep.INFERENCE:
                jobs = executor.map_array(
                    _run_inference_job,
                    [resolved] * len(hdf_files),
                    [repository_root] * len(hdf_files),
                    hdf_files,
                )
                job_id = _array_job_id(jobs, step)
            elif step is DiaSearchStep.SEARCH:
                job_id = _base_job_id(executor.submit(_run_search_job, resolved, raw_files))
            else:
                job_id = _base_job_id(executor.submit(SCALAR_STAGE_RUNNERS[step], resolved, repository_root))
            job_ids[step.value] = job_id
            previous_job_id = job_id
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
