"""DIA search workflow using de novo-predicted spectral libraries."""

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable
from enum import StrEnum
from glob import has_magic
from pathlib import Path

import pandas as pd
from loguru import logger
from omegaconf import DictConfig, ListConfig

from alphanovo.cli import search
from alphanovo.peptides import modification_metadata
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


class SpecLibMode(StrEnum):
    """Spectral-library generation and DIA-NN digestion strategy."""

    HLA = "hla"
    TRYPTIC = "tryptic"


class DIASearchStep(StrEnum):
    """Ordered stages in the DIA search workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SPECLIB = "speclib"
    SEARCH = "search"
    ANALYSIS = "analysis"


DIA_SEARCH_STEPS = tuple(DIASearchStep)
SPECLIB_SCRIPT = Path("scripts") / "dia_search" / "generate_speclib.py"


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
    return None if isinstance(source, (list, ListConfig)) or has_magic(source) else Path(source)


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


def diann_library_accession(name: str) -> str | None:
    """Return the UniMod accession that names an AlphaBase modification in a DIA-NN library.

    Tryptic libraries name modifications by UniMod accession, and the search declares each
    accession with its AlphaBase mass, so DIA-NN can search every modification to which AlphaBase
    assigns an accession. AlphaBase chemistry without one has no library name.

    Examples
    --------
    >>> from alphanovo.cli.dia_search import diann_library_accession
    >>> diann_library_accession("Gln->pyro-Glu@Q^Any_N-term")
    'UniMod:28'
    >>> diann_library_accession("Lactyl@K") is None
    True
    """
    unimod_id = modification_metadata(name).unimod_id
    return None if unimod_id is None else f"UniMod:{unimod_id}"


def form_accessions(forms_paths: list[Path]) -> dict[str, float]:
    """Return the accession and AlphaBase mass of every modification in forms tables.

    Parameters
    ----------
    forms_paths : list of pathlib.Path
        Appended-forms or reference-forms TSVs with a ``mods`` column of semicolon-separated
        AlphaBase names.

    Returns
    -------
    dict[str, float]
        Mass shift in Da, rounded to 1e-6, keyed by UniMod accession.

    Raises
    ------
    ValueError
        If a modification has no accession, since DIA-NN would refuse it and turn off its
        fragmentation-based scoring for the whole search, or if an accession has several masses.
    """
    names = {
        name
        for path in forms_paths
        for mods in pd.read_csv(path, sep="\t", usecols=["mods"], keep_default_na=False)["mods"]
        for name in mods.split(";")
        if name
    }
    unsupported = sorted(name for name in names if diann_library_accession(name) is None)
    if unsupported:
        raise ValueError(
            f"{', '.join(map(str, forms_paths))} list modifications without a UniMod accession, which DIA-NN "
            f"cannot search: {', '.join(unsupported)}. Exclude their forms when writing the table."
        )
    masses: dict[str, set[float]] = {}
    for name in names:
        masses.setdefault(diann_library_accession(name), set()).add(round(modification_metadata(name).mass_shift, 6))
    several = {accession: sorted(mass) for accession, mass in masses.items() if len(mass) != 1}
    if several:
        raise ValueError(f"{', '.join(map(str, forms_paths))} give accessions several masses: {several}")
    return {accession: mass.pop() for accession, mass in masses.items()}


def _forms_paths(config: DictConfig) -> list[Path]:
    return [Path(path) for path in (config.speclib.appended_forms, config.speclib.reference_forms) if path is not None]


def _diann_form_mod_args(config: DictConfig) -> list[str]:
    """Declare the modifications of listed forms that the digestion arguments leave undeclared.

    DIA-NN refuses library modifications it was not told about. Declaring an accession it already
    knows repeats the UniMod mass.
    """
    forms_paths = _forms_paths(config)
    if not forms_paths:
        return []
    declared = {"UniMod:4", *(DIANN_VAR_MOD_VALUES[str(name)].split(",")[0] for name in config.speclib.var_mods)}
    arguments = []
    for accession, mass in sorted(form_accessions(forms_paths).items()):
        if accession not in declared:
            arguments.extend(("--mod", f"{accession},{mass}"))
    return arguments


def _diann_search_args(config: DictConfig) -> list[str]:
    arguments = []
    if config.diann.gen_lib:
        arguments.append("--gen-spec-lib")
    if config.diann.use_quant:
        arguments.append("--use-quant")
    if config.diann.reanalyse:
        arguments.append("--reanalyse")
    if config.diann.individual_mass_acc:
        arguments.append("--individual-mass-acc")
    if config.diann.individual_windows:
        arguments.append("--individual-windows")
    if config.diann.no_norm:
        arguments.append("--no-norm")
    return arguments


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

    match config.diann.protein_inference:
        case "relaxed":
            protein_inference = "--relaxed-prot-inf"
        case "disabled":
            protein_inference = "--no-prot-inf"
        case value:
            raise ValueError(f"Unknown DIA-NN protein inference setting {value!r}")

    search_dir = _diann_search_dir(config)
    command = [
        str(config.tools.diann_exe),
        "--qvalue",
        str(config.diann.qvalue),
        "--threads",
        # SLURM_CPU_BIND=none lets the affinity mask include both threads per core.
        str(len(os.sched_getaffinity(0))),
        "--verbose",
        "1",
        protein_inference,
        "--matrices",
        "--out",
        str(search_dir / "report.tsv"),
        "--temp",
        str(search_dir if temp_dir is None else temp_dir),
        "--out-lib",
        str(search_dir / "report_lib.tsv"),
        "--lib",
        str(config.paths.spectral_library),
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
    command.extend(_diann_form_mod_args(config))
    command.extend(_diann_search_args(config))
    command.extend(("--fasta", str(config.paths.extended_fasta)))
    if config.diann.reannotate:
        command.append("--reannotate")
    for raw_file in raw_files:
        command.extend(("--f", str(raw_file)))
    return command


def _read_diann_version(config: DictConfig) -> str:
    diann_exe = Path(config.tools.diann_exe)
    try:
        result = subprocess.run(  # noqa: S603
            [str(diann_exe), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,  # seconds
            env=diann_environment(config),
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Timed out while reading the DIA-NN version from {diann_exe}.") from error
    match = DIANN_VERSION_PATTERN.search(f"{result.stdout}\n{result.stderr}")
    if match is None:
        raise RuntimeError(f"Could not determine DIA-NN version from {diann_exe}.")
    return match.group(1)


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


def _speclib_inputs(config: DictConfig) -> list[tuple[str, Path]]:
    inputs = []
    if config.speclib.binding_model is not None:
        inputs.append(("binding model", Path(config.speclib.binding_model)))
    if config.speclib.mode == SpecLibMode.HLA and _forms_paths(config):
        raise ValueError("speclib.appended_forms and speclib.reference_forms apply to tryptic mode only.")
    if config.speclib.appended_forms is not None:
        inputs.append(("appended forms", Path(config.speclib.appended_forms)))
    return inputs


def _static_inputs(
    config: DictConfig, steps: tuple[DIASearchStep, ...]
) -> tuple[list[tuple[str, Path]], list[Path], list[Path]]:
    static_paths, hdf_files = search.shared_stage_inputs(config, steps)
    if DIASearchStep.SPECLIB in steps:
        static_paths.extend(_speclib_inputs(config))
    raw_files: list[Path] = []
    if DIASearchStep.SEARCH in steps:
        if config.speclib.mode == SpecLibMode.TRYPTIC:
            unsupported = sorted(set(map(str, config.speclib.var_mods)) - DIANN_VAR_MOD_VALUES.keys())
            if unsupported:
                raise ValueError(f"Unsupported DIA-NN variable modifications: {', '.join(unsupported)}")
        manifest = _dia_manifest_path(config)
        if manifest is not None:
            static_paths.append(("DIA file list", manifest))
        static_paths.append(("DIA-NN executable", Path(config.tools.diann_exe)))
        raw_files = search.read_acquisition_files(config.paths.dia_files)
        duplicates = sorted(
            name for name, count in Counter(raw_file.name for raw_file in raw_files).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"DIA input basenames must be unique: {', '.join(duplicates)}")
        static_paths.extend(("DIA input", raw_file) for raw_file in raw_files)
    return static_paths, hdf_files, raw_files


def _restart_inputs(config: DictConfig, first: DIASearchStep) -> tuple[tuple[str, Path], ...]:
    reference_forms = (
        () if config.speclib.reference_forms is None else (("reference forms", Path(config.speclib.reference_forms)),)
    )
    if first is DIASearchStep.SPECLIB:
        return (("extended FASTA", Path(config.paths.extended_fasta)), *reference_forms)
    if first is DIASearchStep.SEARCH:
        return (
            ("extended FASTA", Path(config.paths.extended_fasta)),
            ("spectral library", Path(config.paths.spectral_library)),
            *reference_forms,
        )
    if first is DIASearchStep.ANALYSIS:
        return (
            ("extended FASTA", Path(config.paths.extended_fasta)),
            ("DIA-NN report", _diann_search_dir(config) / "report.parquet"),
        )
    return ()


def validate_static_inputs(config: DictConfig, steps: tuple[DIASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Validate inputs that are not produced by an earlier selected stage.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the selected DIA search stages.
    steps : tuple[DIASearchStep, ...]
        Ordered stages selected for submission.

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        HDF inputs and DIA inputs discovered during static preflight.
    """
    static_inputs, hdf_files, raw_files = _static_inputs(config, steps)
    search.require_files(static_inputs)
    if config.speclib.reference_forms is not None and config.diann.reannotate:
        raise ValueError(
            "speclib.reference_forms requires diann.reannotate=false: reannotation assigns proteins by DIA-NN's "
            "own digestion, which leaves reference forms outside it without their reference protein."
        )
    # The library stage writes these modifications, so reject unsearchable ones before it runs.
    if DIASearchStep.SPECLIB in steps and config.speclib.appended_forms is not None:
        form_accessions([Path(config.speclib.appended_forms)])
    if raw_files:
        _assert_supported_diann_version(config)
        validate_dotnet_runtime(config)

    return hdf_files, raw_files


def validate_selected_steps(config: DictConfig, steps: tuple[DIASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Validate all inputs and return files used to construct array jobs.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration for the selected DIA search stages.
    steps : tuple[DIASearchStep, ...]
        Ordered stages selected for submission.

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        HDF inputs and DIA inputs discovered during preflight.
    """
    hdf_files, raw_files = validate_static_inputs(config, steps)
    search.require_files(_restart_inputs(config, steps[0]))
    return hdf_files, raw_files


def prepare_speclib_environment(repository_root: Path) -> Path:
    """Build the spectral-library script environment and return its interpreter.

    The script declares its own Python and peptdeep environment in a PEP 723 header. Building it
    before submission lets every speclib job run the same interpreter directly, instead of each
    job asking uv to create the environment in the shared cache at the same time.

    Parameters
    ----------
    repository_root : pathlib.Path
        Repository containing the spectral-library script.

    Returns
    -------
    pathlib.Path
        Python interpreter of the script environment.
    """
    script = str(repository_root / SPECLIB_SCRIPT)
    subprocess.run(["uv", "sync", "--script", script], check=True)  # noqa: S603, S607
    found = subprocess.run(["uv", "python", "find", "--script", script], check=True, capture_output=True, text=True)  # noqa: S603, S607
    return Path(found.stdout.strip())


def run_speclib_job(config: DictConfig, repository_root: Path, python: Path) -> None:
    """Generate a library with reference-only digestion and intact AlphaNovo additions.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Configuration with the extended FASTA input and spectral library destination.
    repository_root : pathlib.Path
        Repository root holding the spectral-library script.
    python : pathlib.Path
        Interpreter of the script environment built by :func:`prepare_speclib_environment`.
    """
    library = Path(config.paths.spectral_library)
    command = [
        str(python),
        str(repository_root / SPECLIB_SCRIPT),
        "--fasta",
        str(config.paths.extended_fasta),
        "--output-dir",
        str(library.parent),
        "--output-name",
        library.name,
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
    command.extend(("--batch-size-ms2", str(config.speclib.batch_size_ms2)))
    command.extend(("--batch-size-rt-ccs", str(config.speclib.batch_size_rt_ccs)))
    if config.speclib.binding_model is not None:
        command.extend(("--binding-model", str(config.speclib.binding_model)))
    if config.speclib.appended_forms is not None:
        command.extend(("--appended-forms", str(config.speclib.appended_forms)))
    if config.speclib.reference_forms is not None:
        command.extend(("--reference-forms", str(config.speclib.reference_forms)))
    subprocess.run(command, cwd=repository_root, check=True)  # noqa: S603


def run_search_job(config: DictConfig, raw_files: list[Path]) -> None:
    """Run the DIA-NN search over all configured files.

    Parameters
    ----------
    config : omegaconf.DictConfig
        DIA-NN settings and paths to the spectral library and extended FASTA.
    raw_files : list of pathlib.Path
        DIA files to search.
    """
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


def _run_analysis_job(config: DictConfig) -> None:
    """Write the DIA search report."""
    output_dir = Path(config.paths.output_dir)
    analyze_diann_report(
        _diann_search_dir(config),
        Path(config.paths.extended_fasta),
        output_dir / "dia_search_report.txt",
    )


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
    steps = search.select_steps(config, DIA_SEARCH_STEPS)
    hdf_files, raw_files = validate_selected_steps(config, steps)
    stage_calls: dict[str, tuple[Callable[..., None], tuple | list[tuple]]] = {
        DIASearchStep.INFERENCE: (search.run_inference_job, [(repository_root, path) for path in hdf_files]),
        DIASearchStep.EXTEND_FASTA: (search.run_extend_fasta_job, ()),
        DIASearchStep.SEARCH: (run_search_job, (raw_files,)),
        DIASearchStep.ANALYSIS: (_run_analysis_job, ()),
    }
    if DIASearchStep.SPECLIB in steps:
        python = prepare_speclib_environment(repository_root)
        stage_calls[DIASearchStep.SPECLIB] = (run_speclib_job, (repository_root, python))
    return search.submit_stages(config, steps, stage_calls, "dia_search_submission.json")
