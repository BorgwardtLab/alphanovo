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

import pyarrow.parquet as pq
import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.extend_fasta import CoverageScope, FilterOptions, extend_fasta, resolve_prediction_paths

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


class SpecLibMode(StrEnum):
    """Spectral-library generation and DIA-NN digestion strategy."""

    HLA = "hla"
    TRYPTIC = "tryptic"


class SpecLibFormat(StrEnum):
    """File format of the predicted spectral library handed to DIA-NN."""

    TSV = "tsv"
    PARQUET = "parquet"


def speclib_path(config: DictConfig) -> Path:
    """Return the spectral-library path for the configured ``speclib.output_format``.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration with ``paths.output_dir`` and ``speclib.output_format``.

    Returns
    -------
    pathlib.Path
        ``speclib.tsv`` or ``speclib.parquet`` below ``paths.output_dir``.

    Raises
    ------
    ValueError
        If ``speclib.output_format`` is not a ``SpecLibFormat`` value.

    Example
    -------
    >>> from omegaconf import OmegaConf
    >>> from alphanovo.cli.dia_search import speclib_path
    >>> config = OmegaConf.create({"paths": {"output_dir": "/run"}, "speclib": {"output_format": "parquet"}})
    >>> speclib_path(config).as_posix()
    '/run/speclib.parquet'
    """
    output_format = SpecLibFormat(str(config.speclib.output_format))
    return Path(config.paths.output_dir) / f"speclib.{output_format}"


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


def _diann_search_args(config: DictConfig, *, use_quant: bool, reanalyse: bool) -> list[str]:
    arguments = []
    if config.diann.gen_lib:
        arguments.append("--gen-spec-lib")
    if use_quant:
        arguments.append("--use-quant")
    if reanalyse:
        arguments.append("--reanalyse")
    return arguments


def _quant_dir(config: DictConfig) -> Path:
    return _diann_search_dir(config) / "quant"


def _library_dir(config: DictConfig) -> Path:
    return _diann_search_dir(config) / "library"


def converted_library_path(config: DictConfig) -> Path:
    """Return DIA-NN's converted copy of the spectral library that every split-search pass reads.

    DIA-NN saves the converted library beside the ``--lib`` path it converts, so the conversion
    job points ``--lib`` at a symlink to the library inside ``<search_dir>/library/`` and the
    copy lands there. A converted library lying beside a ``.parquet`` ``--lib`` is not reused,
    but passing it as ``--lib`` is, with identical search results, so the first-pass tasks and
    the final pass name it directly instead of each converting the library again.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration naming the search output directory and the library format.

    Returns
    -------
    pathlib.Path
        ``<search_dir>/library/<library name>.skyline.speclib``.
    """
    return _library_dir(config) / f"{speclib_path(config).name}.skyline.speclib"


def first_pass_dir(config: DictConfig, index: int) -> Path:
    """Return the output directory of one split first-pass task.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration naming the search output directory.
    index : int
        Position of the task's DIA file in the file list, counted from zero like the Submitit
        array index, so the directory and the task's Submitit log share a number.

    Returns
    -------
    pathlib.Path
        ``<search_dir>/first_pass/<index>``.
    """
    return _diann_search_dir(config) / "first_pass" / str(index)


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


def _diann_arguments(  # noqa: PLR0913  # one argument per flag the passes set differently
    config: DictConfig,
    *,
    out_dir: Path,
    library: Path,
    temp_dir: Path,
    use_quant: bool,
    reanalyse: bool,
    matrices: bool = True,
) -> list[str]:
    command = [
        str(config.tools.diann_exe),
        "--qvalue",
        "0.01",
        "--threads",
        str(diann_threads()),
        "--verbose",
        "1",
        "--relaxed-prot-inf",
    ]
    if matrices:
        command.append("--matrices")
    command += [
        "--out",
        str(out_dir / "report.tsv"),
        "--temp",
        str(temp_dir),
        "--out-lib",
        str(out_dir / "report_lib.tsv"),
        "--lib",
        str(library),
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
    command.extend(_diann_search_args(config, use_quant=use_quant, reanalyse=reanalyse))
    command.extend(("--reannotate", "--fasta", str(Path(config.paths.output_dir) / "extended.fasta")))
    return command


def _diann_command(  # noqa: PLR0913  # one argument per flag the monolithic, first and final passes set differently
    config: DictConfig,
    raw_files: list[Path],
    *,
    out_dir: Path,
    library: Path,
    temp_dir: Path,
    use_quant: bool,
    reanalyse: bool,
) -> list[str]:
    if not raw_files:
        raise ValueError("DIA-NN search requires at least one DIA file.")
    command = _diann_arguments(
        config, out_dir=out_dir, library=library, temp_dir=temp_dir, use_quant=use_quant, reanalyse=reanalyse
    )
    for raw_file in raw_files:
        command.extend(("--f", str(raw_file)))
    return command


def build_library_conversion_command(config: DictConfig) -> list[str]:
    """Build the DIA-NN command that converts the library once for a split search.

    The flags of a first-pass task without a DIA file and without ``--matrices``: DIA-NN loads
    the library, reannotates it against the FASTA, saves the converted copy beside ``--lib``
    (the symlink in ``<search_dir>/library/``) and exits.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    library_dir = _library_dir(config)
    return _diann_arguments(
        config,
        out_dir=library_dir,
        library=library_dir / speclib_path(config).name,
        temp_dir=_quant_dir(config),
        use_quant=False,
        reanalyse=False,
        matrices=False,
    )


def build_diann_command(config: DictConfig, raw_files: list[Path]) -> list[str]:
    """Build the DIA-NN command that searches every DIA file in one process.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.
    raw_files : list[pathlib.Path]
        DIA files to search.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    search_dir = _diann_search_dir(config)
    return _diann_command(
        config,
        raw_files,
        out_dir=search_dir,
        library=speclib_path(config),
        temp_dir=search_dir,
        use_quant=bool(config.diann.use_quant),
        reanalyse=bool(config.diann.reanalyse),
    )


def build_first_pass_command(config: DictConfig, raw_file: Path, index: int) -> list[str]:
    """Build the DIA-NN command of one split first-pass task.

    The task carries the flags of ``build_diann_command`` minus ``--reanalyse``, searches a
    single file, and leaves its ``.quant`` file in the quant directory shared with the final
    pass. ``--lib`` names the converted library the conversion job wrote, so the task loads it in
    seconds and writes no library copy of its own.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.
    raw_file : pathlib.Path
        The one DIA file this task searches.
    index : int
        Position of ``raw_file`` in the DIA file list, counted from zero.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    task_dir = first_pass_dir(config, index)
    return _diann_command(
        config,
        [raw_file],
        out_dir=task_dir,
        library=converted_library_path(config),
        temp_dir=_quant_dir(config),
        use_quant=False,
        reanalyse=False,
    )


def build_final_pass_command(config: DictConfig, raw_files: list[Path]) -> list[str]:
    """Build the DIA-NN command that assembles the split first passes.

    This is ``build_diann_command`` over all files with ``--use-quant`` forced on and ``--temp``
    pointing at the quant directory the first-pass tasks filled, so DIA-NN skips per-file
    quantification and proceeds to the cross-run stages, writing the normal ``report.*`` into
    the search directory. It reads the converted library of the conversion job.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the DIA-NN search command.
    raw_files : list[pathlib.Path]
        Every DIA file the first-pass tasks searched, in file-list order.

    Returns
    -------
    list[str]
        DIA-NN executable and arguments.
    """
    search_dir = _diann_search_dir(config)
    return _diann_command(
        config,
        raw_files,
        out_dir=search_dir,
        library=converted_library_path(config),
        temp_dir=_quant_dir(config),
        use_quant=True,
        reanalyse=bool(config.diann.reanalyse),
    )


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


def _speclib_inputs(config: DictConfig) -> list[tuple[str, Path]]:
    SpecLibFormat(str(config.speclib.output_format))
    inputs: list[tuple[str, Path]] = []
    if config.speclib.binding_model is not None:
        inputs.append(("binding model", Path(config.speclib.binding_model)))
    if config.speclib.ref_binders is not None:
        inputs.append(("reference binders", Path(config.speclib.ref_binders)))
    return inputs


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
        static_paths.extend(("contaminant FASTA", Path(path)) for path in config.paths.contaminants)
    if DiaSearchStep.SPECLIB in steps:
        static_paths.extend(_speclib_inputs(config))
    raw_files: list[Path] = []
    if DiaSearchStep.SEARCH in steps:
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


def _restart_inputs(config: DictConfig, first: DiaSearchStep) -> tuple[tuple[str, Path], ...]:
    output_dir = Path(config.paths.output_dir)
    if first is DiaSearchStep.EXTEND_FASTA:
        return tuple(("prediction CSV", path) for path in resolve_prediction_paths(config.paths.predictions))
    if first is DiaSearchStep.SPECLIB:
        return (("extended FASTA", output_dir / "extended.fasta"),)
    if first is DiaSearchStep.SEARCH:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("spectral library", speclib_path(config)),
        )
    if first is DiaSearchStep.ANALYSIS:
        return (
            ("extended FASTA", output_dir / "extended.fasta"),
            ("DIA-NN report", _diann_search_dir(config) / "report.parquet"),
        )
    return ()


def _assert_split_search_pinned(config: DictConfig) -> None:
    unpinned = [key for key in ("mass_acc", "mass_acc_ms1", "scan_window") if float(config.diann[key]) == 0]
    if unpinned:
        raise ValueError(
            "diann.split_first_pass requires explicit non-zero "
            + ", ".join(f"diann.{key}" for key in unpinned)
            + ". DIA-NN optimises a zero value on the first file it sees, which in a split search is a "
            "different file for every first-pass task, so the tasks would search with tolerances that "
            "disagree with each other and with the final pass; and with --mass-acc alone DIA-NN fixes "
            "MS1 accuracy at 20 ppm unless --mass-acc-ms1 is given."
        )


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
    if DiaSearchStep.SEARCH in steps and config.diann.split_first_pass:
        _assert_split_search_pinned(config)
    for description, path in static_inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description}: {path}")
    if raw_files:
        _assert_supported_diann_version(Path(config.tools.diann_exe))
        validate_dotnet_runtime(config)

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
        Path(config.paths.reference_fasta),
        output_path,
        float(config.filter.min_score),
        FilterOptions(
            use_anchor_bags=True,
            mass_equiv=bool(config.filter.mass_equiv),
            mass_equiv_max_substitutions=int(config.filter.mass_equiv_max_substitutions),
            require_full_coverage=CoverageScope(str(config.filter.require_full_coverage)),
            remove_precursor_penalty=bool(config.filter.remove_precursor_penalty),
            sibling_requires_precursor_fit=bool(config.filter.sibling_requires_precursor_fit),
            min_length=int(config.filter.min_length) if config.filter.min_length is not None else None,
            max_length=int(config.filter.max_length) if config.filter.max_length is not None else None,
            canonical_prefixes=tuple(str(prefix) for prefix in config.filter.canonical_prefixes),
        ),
        contaminant_paths=[Path(path) for path in config.paths.contaminants],
    )
    stats = result.stats
    logger.info(
        "Spectra: seen={} | skipped_no_candidate={} | discarded_canonical={} | discarded_contaminant={} | "
        "explained_noncanonical={} | unexplained={} | appended={} (novel={}, noncanonical={}, "
        "noncanonical_bag_only={}).",
        stats.spectra,
        stats.skipped_no_candidate,
        stats.discarded_canonical,
        stats.discarded_contaminant,
        stats.explained_noncanonical,
        stats.unexplained,
        stats.appended,
        stats.appended_novel,
        stats.appended_noncanonical,
        stats.appended_noncanonical_bag_only,
    )
    logger.info("Wrote {} novel peptides to {}.", stats.appended, output_path)


def _run_speclib_job(config: DictConfig, repository_root: Path) -> None:
    """Run the PEP 723 spectral-library generator."""
    script = repository_root / "scripts" / "dia_search" / "generate_speclib.py"
    library = speclib_path(config)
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
        library.name,
        "--output-format",
        library.suffix.removeprefix("."),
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
    if config.speclib.ref_binders is not None:
        command.extend(("--ref-binders", str(config.speclib.ref_binders)))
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


def _run_library_conversion_job(config: DictConfig) -> None:
    """Convert the spectral library once so every split-search pass can load the converted copy."""
    library_dir = _library_dir(config)
    library_dir.mkdir(parents=True)
    _quant_dir(config).mkdir(exist_ok=True)
    library = speclib_path(config)
    (library_dir / library.name).symlink_to(library.resolve())
    subprocess.run(  # noqa: S603
        build_library_conversion_command(config),
        check=True,
        env=diann_environment(config),
    )
    converted = converted_library_path(config)
    if not converted.is_file():
        raise FileNotFoundError(f"DIA-NN did not write the converted library: {converted}")


def _run_first_pass_job(config: DictConfig, raw_file: Path, index: int) -> None:
    """Search one DIA file in a Submitit array task and leave its ``.quant`` file for the final pass."""
    task_dir = first_pass_dir(config, index)
    task_dir.mkdir(parents=True)
    subprocess.run(  # noqa: S603
        build_first_pass_command(config, raw_file, index),
        check=True,
        env=diann_environment(config),
    )


def _run_final_pass_job(config: DictConfig, raw_files: list[Path]) -> None:
    """Assemble the first-pass ``.quant`` files into the search report."""
    report = _diann_search_dir(config) / "report.parquet"
    if report.exists():
        raise FileExistsError(f"DIA-NN report already exists: {report}")
    quant_dir = _quant_dir(config)
    logger.info("Final pass over {} quant files in {}.", len(list(quant_dir.glob("*.quant"))), quant_dir)
    subprocess.run(  # noqa: S603
        build_final_pass_command(config, raw_files),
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
            launcher = resolved.workflow.stages[step.value].launcher
            executor = submitit_executor(launcher, dependency_ids)
            if step is DiaSearchStep.INFERENCE:
                jobs = executor.map_array(
                    _run_inference_job,
                    [resolved] * len(hdf_files),
                    [repository_root] * len(hdf_files),
                    hdf_files,
                )
                job_id = _array_job_id(jobs, step)
            elif step is DiaSearchStep.SEARCH and resolved.diann.split_first_pass:
                conversion_id = _base_job_id(executor.submit(_run_library_conversion_job, resolved))
                job_ids["search_library_conversion"] = conversion_id
                logger.info("Submitted {} library conversion as SLURM job {}.", step.value, conversion_id)
                first_passes = submitit_executor(launcher, (conversion_id,)).map_array(
                    _run_first_pass_job,
                    [resolved] * len(raw_files),
                    raw_files,
                    list(range(len(raw_files))),
                )
                first_pass_id = _array_job_id(first_passes, step)
                job_ids["search_first_pass"] = first_pass_id
                logger.info("Submitted {} first pass as SLURM array {}.", step.value, first_pass_id)
                final_executor = submitit_executor(launcher, (first_pass_id,))
                job_id = _base_job_id(final_executor.submit(_run_final_pass_job, resolved, raw_files))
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
