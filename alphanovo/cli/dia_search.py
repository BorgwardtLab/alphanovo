"""Reusable operations for AlphaNovo DIA search workflows."""

import difflib
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pyarrow.parquet as pq
import submitit
import yaml
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta

ALL_20_CUT = "--cut K*;R*;G*;A*;V*;L*;I*;P*;F*;W*;M*;S*;T*;C*;Y*;H*;D*;E*;N*;Q*"
CYSTEINYL_MODS = "--mod Cysteinyl;119.004099 --mod Cysteinyl@C;119.004099"
TRYPTIC_CUT = "--cut K*;R*"
# DIA-NN variable-modification flags keyed by their peptdeep modification name. Semicolons stand
# in for commas because the DIA-NN orchestrator converts ';' back to ',' to survive SLURM parsing.
DIANN_VAR_MOD_FLAGS = {
    "Oxidation@M": "--var-mod UniMod:35;15.994915;M",
    "Acetyl@Protein_N-term": "--var-mod UniMod:1;42.010565;*n",
}
BASH_EXECUTABLE = "/usr/bin/bash"
EXPECTED_DIANN_VERSION_PREFIX = "2.3."
DIANN_VERSION_PATTERN = re.compile(r"^DIA-NN\s+([0-9]+(?:\.[0-9]+){1,2})\b", re.MULTILINE)

DIANN_CONFIG_DEFAULTS: dict[str, str] = {
    "mass_acc": "0",
    "mass_acc_ms1": "0",
    "scan_window": "0",
    "reanalyse": "yes",
    "gen_lib": "yes",
    "use_quant": "no",
    "min_pep_len": "7",
    "max_pep_len": "30",
    "min_pr_mz": "300",
    "max_pr_mz": "1800",
    "min_fr_mz": "200",
    "max_fr_mz": "1800",
    "full_unimod": "no",
}
# DIA-NN config keys computed from other configuration, mapped to the field that produced them.
# Overriding one warns, because the spectral library was built from the configured value.
DIANN_DERIVED_KEYS: dict[str, str] = {
    "INPUT_FILELIST_DIR": "paths.output_dir",
    "OUT_DIR": "paths.output_dir",
    "DIANN_EXE": "tools.diann_exe",
    "SPECLIB": "paths.output_dir/speclib.tsv",
    "FASTA": "paths.output_dir/extended.fasta",
    "partition": "slurm.partitions.cpu",
    "nodelist": "slurm.diann.nodelist",
    "min_pr_charge": "speclib.charge_min",
    "max_pr_charge": "speclib.charge_max",
    "missed_cleavages": "speclib.missed_cleavages",
    "custom_mods": "speclib.mode and speclib.var_mods",
    "cpus_first_search": "slurm.diann.first_search.cpus",
    "mem_first_search": "slurm.diann.first_search.mem",
    "time_first_search": "slurm.diann.first_search.time",
    "cpus_second_search": "slurm.diann.second_search.cpus",
    "mem_second_search": "slurm.diann.second_search.mem",
    "time_second_search": "slurm.diann.second_search.time",
}
# The orchestrator sources the config file and reads exactly these names, so a key outside this set
# would be assigned to an unused shell variable and the run would silently use the default instead.
DIANN_CONFIG_KEYS: tuple[str, ...] = (*DIANN_CONFIG_DEFAULTS, *DIANN_DERIVED_KEYS)


class SpecLibMode(StrEnum):
    """Spectral-library generation strategy for a DIA search run.

    ``hla`` selects reference peptides with an MHC binding classifier and predicts spectra with
    the HLA peptdeep models; ``tryptic`` digests reference proteins with an enzyme and predicts
    spectra with the generic peptdeep models. The mode also switches the DIA-NN digestion flags.
    """

    HLA = "hla"
    TRYPTIC = "tryptic"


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


RESOURCE_CONFIG_KEYS: dict[DiaSearchStep, str] = {
    DiaSearchStep.INFERENCE: "inference",
    DiaSearchStep.EXTEND_FASTA: "extend_fasta",
    DiaSearchStep.SPECLIB: "speclib",
    DiaSearchStep.SEARCH: "search",
    DiaSearchStep.ANALYSIS: "analysis",
}
GPU_STEPS = {DiaSearchStep.INFERENCE, DiaSearchStep.SPECLIB}
RECOMMENDED_DIANN_RESOURCES: dict[str, SlurmResources] = {
    "first_search": SlurmResources(cpus=10, mem="110GB", time_limit="5:00:00"),
    "second_search": SlurmResources(cpus=64, mem="450GB", time_limit="14-00:00:00"),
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
    cpu_partitions : list[str]
        SLURM CPU partitions used for CPU-only workflow and DIA-NN jobs.
    gpu_partitions : list[str]
        SLURM GPU partitions used for inference and spectral-library generation.
    resources : dict[DiaSearchStep, SlurmResources]
        SLURM resources for each outer workflow step.
    diann_first_search : SlurmResources
        Resources for DIA-NN first-search array jobs.
    diann_second_search : SlurmResources
        Resources for the DIA-NN second-search job.
    diann_nodelist : str | None
        Optional SLURM nodelist for inner DIA-NN jobs.
    diann_extra : dict[str, str]
        DIA-NN orchestrator config overrides from the optional ``diann.extra`` YAML section.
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
    speclib_mode: SpecLibMode
    hla_threshold: float
    binding_model: Path | None
    min_len: int
    max_len: int
    charge_min: int
    charge_max: int
    missed_cleavages: int
    var_mods: list[str]
    max_var_mods: int
    cpu_partitions: list[str]
    gpu_partitions: list[str]
    resources: dict[DiaSearchStep, SlurmResources]
    diann_first_search: SlurmResources
    diann_second_search: SlurmResources
    diann_nodelist: str | None
    max_parallel: int
    diann_extra: dict[str, str]


def _optional_path(value: str | None) -> Path | None:
    """Return ``Path(value)`` for a non-empty value, otherwise ``None``."""
    return Path(value) if value else None


def _config_relative_path(value: str, config_path: Path) -> Path:
    """Resolve a path value relative to its YAML config file."""
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def _partition_list(value: list[str]) -> list[str]:
    """Return a non-empty SLURM partition list from YAML data."""
    if isinstance(value, str):
        raise TypeError("SLURM partitions must be YAML lists, not comma-separated strings.")
    partitions = [str(partition) for partition in value]
    if not partitions:
        raise ValueError("SLURM partition lists must not be empty.")
    return partitions


def _load_slurm_resource(raw: dict, *, allow_gres: bool = True) -> SlurmResources:
    """Load a SLURM resource mapping from config."""
    return SlurmResources(
        cpus=int(raw["cpus"]),
        mem=str(raw["mem"]),
        time_limit=str(raw["time"]),
        gres=(str(raw["gres"]) if allow_gres and raw["gres"] is not None else None),
    )


def _join_partitions(partitions: list[str]) -> str:
    """Return a comma-separated SLURM partition argument."""
    return ",".join(partitions)


def _workflow_partitions(config: DiaSearchConfig, step: DiaSearchStep) -> str:
    """Return the SLURM partition string for an outer workflow step."""
    return _join_partitions(config.gpu_partitions if step in GPU_STEPS else config.cpu_partitions)


def _warn_if_diann_resource_override(name: str, configured: SlurmResources, recommended: SlurmResources) -> None:
    """Warn when DIA-NN resources differ from reviewed defaults."""
    if (configured.cpus, configured.mem, configured.time_limit) == (
        recommended.cpus,
        recommended.mem,
        recommended.time_limit,
    ):
        return
    logger.warning(
        "DIA-NN {} resources differ from recommended defaults: "
        "configured cpus={}, mem={}, time={}; recommended cpus={}, mem={}, time={}",
        name,
        configured.cpus,
        configured.mem,
        configured.time_limit,
        recommended.cpus,
        recommended.mem,
        recommended.time_limit,
    )


def _read_diann_version(diann_exe: Path) -> str:
    """Return the DIA-NN version reported by an executable."""
    result = subprocess.run(  # noqa: S603
        [str(diann_exe), "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = f"{result.stdout}\n{result.stderr}"
    match = DIANN_VERSION_PATTERN.search(output)
    if match is None:
        raise RuntimeError(f"Could not determine DIA-NN version from {diann_exe}. Output:\n{output.strip()}")
    return match.group(1)


def _assert_supported_diann_version(diann_exe: Path) -> None:
    """Fail loudly unless the configured DIA-NN executable is version 2.3.x."""
    version = _read_diann_version(diann_exe)
    if not version.startswith(EXPECTED_DIANN_VERSION_PREFIX):
        raise ValueError(f"DIA-NN 2.3.x is required for this workflow; found {version} at {diann_exe}.")
    logger.info("Using DIA-NN {} from {}.", version, diann_exe)


def _merge_config(defaults: dict, overrides: dict) -> dict:
    """Recursively merge config dictionaries with override values winning."""
    merged = dict(defaults)
    for key, value in overrides.items():
        if key == "defaults":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_slurm_profile(raw_slurm: dict, profile_name: str | None = None) -> dict:
    """Apply a named SLURM profile to a SLURM config mapping."""
    if "profiles" not in raw_slurm:
        return raw_slurm
    selected_profile = str(profile_name if profile_name is not None else raw_slurm["profile"])
    profiles = raw_slurm["profiles"]
    if selected_profile not in profiles:
        raise KeyError(f"Unknown SLURM profile: {selected_profile}")
    slurm = _merge_config(raw_slurm, {"profile": selected_profile})
    return _merge_config(slurm, profiles[selected_profile])


def _load_slurm_config(raw_slurm: dict, config_path: Path) -> dict:
    """Load SLURM config, merging optional shared defaults and selected profile."""
    if "defaults" not in raw_slurm:
        return _apply_slurm_profile(raw_slurm)
    defaults_path = config_path.parent / str(raw_slurm["defaults"])
    with defaults_path.open("r", encoding="utf-8") as handle:
        raw_defaults = yaml.safe_load(handle)
    default_slurm = raw_defaults["slurm"]
    if "profiles" in default_slurm:
        profile_name = str(raw_slurm.get("profile", default_slurm["profile"]))
        default_slurm = _apply_slurm_profile(default_slurm, profile_name=profile_name)
    return _merge_config(default_slurm, raw_slurm)


def _assert_known_diann_keys(overrides: Iterable[str], *, origin: str) -> None:
    """Raise if an override names a DIA-NN config key the orchestrator does not read.

    Parameters
    ----------
    overrides : collections.abc.Iterable[str]
        Override keys to validate.
    origin : str
        Label for the override source, used in the error message.

    Raises
    ------
    KeyError
        If a key is not read by the orchestrator, which would make the override a silent no-op.
    """
    for key in overrides:
        if key not in DIANN_CONFIG_KEYS:
            suggestion = difflib.get_close_matches(key, DIANN_CONFIG_KEYS, n=1)
            hint = f" Did you mean {suggestion[0]!r}?" if suggestion else ""
            raise KeyError(f"Unknown DIA-NN config key {key!r} in {origin}; the orchestrator ignores it.{hint}")


def _diann_config_value(value: object) -> str:
    """Render a YAML scalar as a DIA-NN orchestrator config value.

    Booleans render as ``yes``/``no``. PyYAML parses YAML 1.1, where a bare ``yes`` is ``True``,
    and the orchestrator tests these flags with ``[[ "${flag}" == "yes" ]]``. Plain ``str`` would
    yield ``"True"`` and silently disable the flag the operator just enabled.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _load_diann_extra(raw: dict) -> dict[str, str]:
    """Load the optional ``diann.extra`` override mapping from config."""
    if "diann" not in raw:
        return {}
    extra = {str(key): _diann_config_value(value) for key, value in raw["diann"]["extra"].items()}
    _assert_known_diann_keys(extra, origin="diann.extra")
    return extra


def load_dia_search_config(path: Path) -> DiaSearchConfig:
    """Load a DIA search YAML configuration.

    Every key is read directly after optional shared SLURM defaults are merged,
    so a missing section or value raises ``KeyError`` instead of silently
    falling back. Optional paths (``checkpoint``, ``hdf_dir``,
    ``binding_model``) must still be present as keys but may be ``null``.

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
    slurm = _load_slurm_config(raw["slurm"], path)
    return DiaSearchConfig(
        checkpoint=_optional_path(paths["checkpoint"]),
        reference_fasta=Path(paths["reference_fasta"]),
        hdf_dir=_optional_path(paths["hdf_dir"]),
        predictions=list(paths["predictions"]),
        output_dir=Path(paths["output_dir"]),
        dia_files=Path(paths["dia_files"]),
        diann_exe=Path(tools["diann_exe"]),
        diann_scripts_dir=_config_relative_path(tools["diann_scripts_dir"], path),
        inference_overrides=list(inference["hydra_overrides"]),
        min_score=float(filtering["min_score"]),
        require_full_coverage=bool(filtering["require_full_coverage"]),
        mass_equiv=bool(filtering["mass_equiv"]),
        speclib_mode=SpecLibMode(str(speclib["mode"])),
        hla_threshold=float(speclib["hla_threshold"]),
        binding_model=_optional_path(speclib["binding_model"]),
        min_len=int(speclib["min_len"]),
        max_len=int(speclib["max_len"]),
        charge_min=int(speclib["charge_min"]),
        charge_max=int(speclib["charge_max"]),
        missed_cleavages=int(speclib["missed_cleavages"]),
        var_mods=list(speclib["var_mods"]),
        max_var_mods=int(speclib["max_var_mods"]),
        cpu_partitions=_partition_list(slurm["partitions"]["cpu"]),
        gpu_partitions=_partition_list(slurm["partitions"]["gpu"]),
        resources={step: _load_slurm_resource(slurm["resources"][key]) for step, key in RESOURCE_CONFIG_KEYS.items()},
        diann_first_search=_load_slurm_resource(slurm["diann"]["first_search"], allow_gres=False),
        diann_second_search=_load_slurm_resource(slurm["diann"]["second_search"], allow_gres=False),
        diann_nodelist=slurm["diann"]["nodelist"] or None,
        max_parallel=int(slurm["diann"]["max_parallel"]),
        diann_extra=_load_diann_extra(raw),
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


def _diann_digest_flags(config: DiaSearchConfig) -> tuple[str, int, int]:
    """Return DIA-NN ``(custom_mods, min_pr_charge, max_pr_charge)`` for the configured mode.

    HLA searches use a non-specific 20-residue cut plus the Cysteinyl modification and keep the
    established charge 1-4 window. Tryptic searches use trypsin, fixed carbamidomethyl, N-term Met
    excision, the configured variable modifications, and the configured precursor-charge range.
    """
    if config.speclib_mode is SpecLibMode.HLA:
        return f"{CYSTEINYL_MODS} {ALL_20_CUT}", 1, 4
    flags = [TRYPTIC_CUT, "--unimod4", "--met-excision", f"--var-mods {config.max_var_mods}"]
    flags.extend(DIANN_VAR_MOD_FLAGS[name] for name in config.var_mods)
    return " ".join(flags), config.charge_min, config.charge_max


def _diann_config_values(config: DiaSearchConfig, speclib: Path, fasta: Path) -> dict[str, str]:
    """Return the DIA-NN orchestrator config keys, before any override is applied."""
    custom_mods, min_pr_charge, max_pr_charge = _diann_digest_flags(config)
    return {
        "INPUT_FILELIST_DIR": str(config.output_dir),
        "OUT_DIR": str(config.output_dir),
        "DIANN_EXE": str(config.diann_exe),
        "SPECLIB": str(speclib),
        "FASTA": str(fasta),
        "partition": _join_partitions(config.cpu_partitions),
        "nodelist": config.diann_nodelist or "",
        "min_pr_charge": str(min_pr_charge),
        "max_pr_charge": str(max_pr_charge),
        "missed_cleavages": str(config.missed_cleavages),
        "custom_mods": custom_mods,
        "cpus_first_search": str(config.diann_first_search.cpus),
        "mem_first_search": config.diann_first_search.mem,
        "time_first_search": config.diann_first_search.time_limit,
        "cpus_second_search": str(config.diann_second_search.cpus),
        "mem_second_search": config.diann_second_search.mem,
        "time_second_search": config.diann_second_search.time_limit,
        **DIANN_CONFIG_DEFAULTS,
    }


def _apply_diann_overrides(
    values: dict[str, str], overrides: dict[str, str], *, origin: str, owners: dict[str, str]
) -> dict[str, str]:
    """Merge DIA-NN config overrides over existing values, warning on contradictions.

    Parameters
    ----------
    values : dict[str, str]
        Current config keys and values.
    overrides : dict[str, str]
        Overrides to merge on top. Overrides win.
    origin : str
        Label for the override source, used in messages.
    owners : dict[str, str]
        Maps a key to a description of the configuration its current value came from. Overriding
        one of these with a different value warns, because the value is used elsewhere in the
        workflow and the two can now disagree.

    Returns
    -------
    dict[str, str]
        Merged config keys and values.

    Raises
    ------
    KeyError
        If an override names a key the orchestrator does not read.
    """
    _assert_known_diann_keys(overrides, origin=origin)
    merged = dict(values)
    for key, value in overrides.items():
        if key in owners and value != values[key]:
            logger.warning(
                "{} sets {}={!r}, overriding {} which gives {!r}.", origin, key, value, owners[key], values[key]
            )
        merged[key] = value
    return merged


def run_diann_search(
    config: DiaSearchConfig, *, skip_first_search: bool = False, overrides: dict[str, str] | None = None
) -> Path:
    """Run the established DIA-NN orchestration scripts for an extended library.

    Parameters
    ----------
    config : DiaSearchConfig
        Workflow configuration.
    skip_first_search : bool
        Reuse first-pass quantification results when available.
    overrides : dict[str, str] | None
        DIA-NN orchestrator config overrides, winning over both the defaults and ``diann.extra``.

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
    _assert_supported_diann_version(config.diann_exe)

    _warn_if_diann_resource_override(
        "first-search", config.diann_first_search, RECOMMENDED_DIANN_RESOURCES["first_search"]
    )
    _warn_if_diann_resource_override(
        "second-search", config.diann_second_search, RECOMMENDED_DIANN_RESOURCES["second_search"]
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    values = _diann_config_values(config, speclib, fasta)
    values = _apply_diann_overrides(values, config.diann_extra, origin="diann.extra", owners=DIANN_DERIVED_KEYS)
    values = _apply_diann_overrides(
        values,
        overrides or {},
        origin="--set",
        owners=DIANN_DERIVED_KEYS | dict.fromkeys(config.diann_extra, "diann.extra"),
    )
    config_path = config.output_dir / "diann.config"
    # The orchestrator sources this file, so quoting is only about surviving values with spaces or
    # shell metacharacters; shlex.quote leaves plain values bare.
    config_path.write_text("".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items()), encoding="utf-8")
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
    ]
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
    dependency: str | None = None


@dataclass(slots=True)
class _SubmitArrayJob:
    name: str
    commands: list[str]
    partition: str
    resources: SlurmResources
    array_parallelism: int


def _submit_inference_job(config: DiaSearchConfig, submit_array: Callable[[_SubmitArrayJob], str]) -> str:
    """Submit the AlphaNovo inference array and return its SLURM job ID."""
    if config.checkpoint is None or config.hdf_dir is None:
        raise ValueError("paths.checkpoint and paths.hdf_dir are required when submitting inference.")
    hdf_files = sorted(config.hdf_dir.glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {config.hdf_dir}")

    manifest = config.output_dir / "inference_manifest.txt"
    manifest.write_text("\n".join(str(path) for path in hdf_files) + "\n", encoding="utf-8")
    base_command = shlex.join(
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
    commands = [f"{base_command} inference.peak_path={shlex.quote(str(hdf_file))}" for hdf_file in hdf_files]
    return submit_array(
        _SubmitArrayJob(
            name="alphanovo-inference",
            commands=commands,
            partition=_join_partitions(config.gpu_partitions),
            resources=config.resources[DiaSearchStep.INFERENCE],
            array_parallelism=16,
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
    overrides: dict[str, str],
) -> tuple[_SubmitSpec, ...]:
    """Return ordered non-inference SLURM job specs."""
    command_prefix = "uv run --no-sync python scripts/dia_search.py"
    inference_predictions = config.output_dir / "predictions" / "*_predictions.csv"
    prediction_args = (
        f" --predictions {shlex.quote(str(inference_predictions))}" if skip_to == DiaSearchStep.INFERENCE else ""
    )
    override_args = "".join(f" --set {shlex.quote(f'{key}={value}')}" for key, value in overrides.items())
    quoted_config = shlex.quote(str(config_path))
    return (
        _SubmitSpec(
            step=DiaSearchStep.EXTEND_FASTA,
            key="extend-fasta",
            name="extend-fasta",
            command=f"{command_prefix} extend-fasta --config {quoted_config}{prediction_args}",
            partition=_workflow_partitions(config, DiaSearchStep.EXTEND_FASTA),
            resources=config.resources[DiaSearchStep.EXTEND_FASTA],
        ),
        _SubmitSpec(
            step=DiaSearchStep.SPECLIB,
            key="speclib",
            name="generate-speclib",
            command=f"{command_prefix} generate-speclib --config {quoted_config}",
            partition=_workflow_partitions(config, DiaSearchStep.SPECLIB),
            resources=config.resources[DiaSearchStep.SPECLIB],
        ),
        _SubmitSpec(
            step=DiaSearchStep.SEARCH,
            key="search",
            name="diann-search",
            command=f"{command_prefix} search --config {quoted_config}{override_args}",
            partition=_workflow_partitions(config, DiaSearchStep.SEARCH),
            resources=config.resources[DiaSearchStep.SEARCH],
        ),
        _SubmitSpec(
            step=DiaSearchStep.ANALYSIS,
            key="analysis",
            name="dia-analysis",
            command=f"{command_prefix} analyze --config {quoted_config}",
            partition=_workflow_partitions(config, DiaSearchStep.ANALYSIS),
            resources=config.resources[DiaSearchStep.ANALYSIS],
        ),
    )


def _run_job_script(script: Path) -> None:
    """Run a generated workflow shell script inside a submitit job."""
    subprocess.run([str(script)], check=True)  # noqa: S603


def _run_shell_command(command: str, repository_root: Path) -> None:
    """Run a workflow command inside a submitit array task."""
    subprocess.run([BASH_EXECUTABLE, "-lc", command], cwd=repository_root, check=True)  # noqa: S603


def _base_job_id(job: submitit.Job) -> str:
    """Return the SLURM array base job ID for dependency wiring."""
    return str(job.job_id).split("_", maxsplit=1)[0]


def _submitit_executor(  # noqa: PLR0913
    logs_dir: Path,
    job_name: str,
    partition: str,
    resources: SlurmResources,
    *,
    dependency: str | None = None,
    array_parallelism: int | None = None,
) -> submitit.AutoExecutor:
    """Create a submitit executor for one workflow job."""
    executor = submitit.AutoExecutor(folder=logs_dir / "submitit")
    executor.update_parameters(
        slurm_job_name=job_name,
        slurm_partition=partition,
        cpus_per_task=resources.cpus,
        slurm_mem=resources.mem,
        slurm_time=resources.time_limit,
        slurm_gres=resources.gres,
        slurm_dependency=dependency,
        slurm_array_parallelism=array_parallelism,
        slurm_use_srun=False,
    )
    return executor


def submit_dia_search_pipeline(
    config_path: Path,
    repository_root: Path,
    skip_to: DiaSearchStep = DiaSearchStep.INFERENCE,
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Submit inference through DIA-NN analysis as dependent SLURM jobs.

    Parameters
    ----------
    config_path : pathlib.Path
        DIA search YAML configuration.
    repository_root : pathlib.Path
        Repository root used by submitted commands.
    skip_to : DiaSearchStep, optional
        First workflow step to submit. Earlier steps are skipped.
    overrides : dict[str, str] | None
        DIA-NN orchestrator config overrides forwarded to the search job.

    Returns
    -------
    dict[str, str]
        Submitted SLURM job IDs by workflow step.

    Raises
    ------
    ValueError
        If inference-specific configuration is incomplete.
    KeyError
        If an override names a key the DIA-NN orchestrator does not read.
    """
    # Validated here rather than only in the search job, which starts hours later.
    _assert_known_diann_keys(overrides or {}, origin="--set")
    config = load_dia_search_config(config_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = config.output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    def submit(job: _SubmitJob) -> str:
        script = config.output_dir / f"run_{job.name}.sh"
        script.write_text(
            f"#!/bin/bash -l\nset -euo pipefail\ncd {shlex.quote(str(repository_root))}\n{job.command}\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        executor = _submitit_executor(
            logs_dir,
            job.name,
            job.partition,
            job.resources,
            dependency=f"afterok:{job.dependency}" if job.dependency is not None else None,
        )
        return _base_job_id(executor.submit(_run_job_script, script))

    def submit_array(job: _SubmitArrayJob) -> str:
        executor = _submitit_executor(
            logs_dir,
            job.name,
            job.partition,
            job.resources,
            array_parallelism=job.array_parallelism,
        )
        roots = [repository_root] * len(job.commands)
        jobs = executor.map_array(_run_shell_command, job.commands, roots)
        if not jobs:
            raise RuntimeError(f"No submitit jobs were created for {job.name}")
        return _base_job_id(jobs[0])

    job_ids: dict[str, str] = {}
    dependency: str | None = None
    start_index = SUBMIT_STEPS.index(skip_to)
    if skip_to == DiaSearchStep.INFERENCE:
        dependency = _submit_inference_job(config, submit_array)
        job_ids["inference"] = dependency

    for spec in _downstream_submit_specs(config_path, config, skip_to, overrides or {}):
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
