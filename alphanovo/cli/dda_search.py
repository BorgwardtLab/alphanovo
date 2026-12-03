"""Run DDA discovery through inference, FASTA extension, MSFragger and analysis.

Inference, FASTA filtering and SLURM submission helpers are shared with DIA. The
DDA search stage runs stock FragPipe: MSFragger digests every database entry,
appended AlphaNovo peptides included, with the digestion and modification
settings of the DIA searches. Reference proteins get whole-sequence decoys and
appended peptides get decoys reversed except for their C-terminal residue.
Experiments can also call the prepared-search worker directly.
"""

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyteomics import fasta

from alphanovo.cli import search
from alphanovo.constants.search import ACCEPT_PROBABILITY, APPENDED_PREFIX, DECOY_PREFIX
from alphanovo.entrapment.accepted_psms import appended_only, iter_accepted_psms
from alphanovo.utils.fragpipe import (
    FragPipeRuntime,
    fragpipe_command,
    fragpipe_environment,
    prepare_acquisitions,
    read_fragpipe_manifest,
    slice_array_python,
    write_fragpipe_manifest,
)
from alphanovo.utils.io import dict2json, read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence

# Replaces only the FASTA path of a FragPipe workflow and leaves every other byte of the template as written.
DATABASE_LINE = re.compile(r"^([ \t]*database\.db-path[ \t]*=)[^\r\n]*", re.MULTILINE)
INPUT_PATHS = ("target_decoy_fasta", "fragpipe_workflow", "fragpipe_manifest")
TOOL_PATHS = ("fragpipe", "tools_folder", "java_home")
# FragPipe passes its thread count to Percolator, which rejects more than 128.
PERCOLATOR_MAX_THREADS = 128


class DDASearchStep(StrEnum):
    """Stages of the DDA discovery workflow."""

    INFERENCE = "inference"
    EXTEND_FASTA = "extend_fasta"
    SEARCH = "search"
    ANALYSIS = "analysis"


DDA_SEARCH_STEPS = tuple(DDASearchStep)
SEARCH_STAGE_DIRECTORIES = ("search_inputs", "search")


def workflow_fields(contents: str) -> dict[str, str]:
    """Parse the ``key=value`` settings of a FragPipe workflow.

    Parameters
    ----------
    contents : str
        Text of a FragPipe workflow file.

    Returns
    -------
    dict of str to str
        Settings in file order, without comments and blank lines.

    Raises
    ------
    ValueError
        If a line has no ``=`` or repeats a key.
    """
    fields = {}
    for line in contents.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key.strip() in fields:
            raise ValueError(f"Invalid or repeated FragPipe workflow field: {line}")
        fields[key.strip()] = value.strip()
    return fields


def _check_workflow_fields(fields: dict[str, str]) -> None:
    if fields.get("database.decoy-tag") != DECOY_PREFIX:
        raise ValueError(f"FragPipe workflow must set database.decoy-tag={DECOY_PREFIX}")
    if fields.get("msfragger.run-msfragger") != "true":
        raise ValueError("FragPipe workflow must set msfragger.run-msfragger=true")


def read_workflow(path: Path) -> str:
    """Read a FragPipe workflow, keeping its line endings.

    Parameters
    ----------
    path : Path
        FragPipe workflow file.

    Returns
    -------
    str
        Unmodified file contents.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        return handle.read()


def _search_resources(config: DictConfig) -> tuple[int, int]:
    memory_gb = config.workflow.stages.search.mem_gb
    ram_gb = config.msfragger.ram_gb
    if ram_gb >= memory_gb:
        raise ValueError("msfragger.ram_gb must be below workflow.stages.search.mem_gb")
    slice_tasks = config.workflow.stages.search_slices
    if slice_tasks is not None:
        if config.msfragger.database_slices < 2:
            raise ValueError("workflow.stages.search_slices needs msfragger.database_slices of at least 2")
        if config.msfragger.slice_ram_gb is None or config.msfragger.slice_ram_gb >= slice_tasks.mem_gb:
            raise ValueError("msfragger.slice_ram_gb must be set below workflow.stages.search_slices.mem_gb")
    return ram_gb, config.workflow.stages.search.cpus_per_task


def validate_dda_search_inputs(config: DictConfig) -> DictConfig:
    """Read the configured files and check the search workflow and resources.

    Parameters
    ----------
    config : DictConfig
        Prepared FASTA, FragPipe workflow, acquisition manifest and search resources.

    Returns
    -------
    DictConfig
        Configuration with resolved paths.
    """
    resolved = cast("DictConfig", OmegaConf.create(OmegaConf.to_container(config, resolve=True, throw_on_missing=True)))
    for name in (*INPUT_PATHS, "output_dir"):
        resolved.paths[name] = str(Path(resolved.paths[name]).expanduser().resolve())
    for name in TOOL_PATHS:
        resolved.tools[name] = str(Path(resolved.tools[name]).expanduser().resolve())
    search.require_files(("DDA search input", path) for path in input_paths(resolved).values())
    _search_resources(resolved)
    _check_workflow_fields(workflow_fields(read_workflow(Path(resolved.paths.fragpipe_workflow))))
    return resolved


def input_paths(config: DictConfig) -> dict[str, Path]:
    """List the files a prepared DDA search reads.

    Parameters
    ----------
    config : DictConfig
        Prepared search configuration with ``paths`` and ``tools``.

    Returns
    -------
    dict of str to Path
        Configured inputs, the FragPipe and Java executables and every acquisition of the manifest.
    """
    paths = {name: Path(config.paths[name]) for name in INPUT_PATHS}
    paths.update(fragpipe=Path(config.tools.fragpipe), java=Path(config.tools.java_home) / "bin" / "java")
    paths.update(
        {
            f"acquisition_{number}": path
            for number, path in enumerate(read_fragpipe_manifest(Path(config.paths.fragpipe_manifest)))
        }
    )
    return paths


@contextmanager
def _search_logging(stage: Path) -> Iterator[None]:
    sinks = [logger.add(sys.stdout), logger.add(stage / "dda_search.log", mode="x")]
    try:
        yield
    except Exception:
        logger.exception("DDA search failed: {}", stage)
        raise
    finally:
        for sink in sinks:
            logger.remove(sink)


def _search_workflow(config: DictConfig, stage: Path) -> Path:
    contents = read_workflow(Path(config.paths.fragpipe_workflow))
    # MSFragger writes its peptide index next to the database, so every search reads a private link.
    database = stage / "database" / Path(config.paths.target_decoy_fasta).name
    database.parent.mkdir()
    database.symlink_to(Path(config.paths.target_decoy_fasta).resolve())
    rewritten, count = DATABASE_LINE.subn(lambda match: match[1] + str(database), contents)
    if count != 1:
        raise ValueError("FragPipe workflow must contain one database.db-path line")
    workflow = stage / "search.workflow"
    with workflow.open("x", newline="", encoding="utf-8") as handle:
        handle.write(rewritten)
    return workflow


def _execute_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    stage = Path(config.paths.output_dir)
    if scratch_root is not None and not scratch_root.is_dir():
        raise NotADirectoryError(f"DDA scratch root is unavailable: {scratch_root}")
    stage.mkdir(parents=True, exist_ok=False)
    directory_context = (
        nullcontext(str(stage))
        if scratch_root is None
        else TemporaryDirectory(prefix=f"alphanovo-dda-{stage.name}-", dir=scratch_root)
    )
    with _search_logging(stage), directory_context as directory:
        execution_root = Path(directory)
        manifest, execution_inputs = prepare_acquisitions(
            Path(config.paths.fragpipe_manifest),
            stage,
            acquisition_dir=execution_root / "inputs",
            copy=scratch_root is not None,
        )
        ram_gb, threads_configured = _search_resources(config)
        threads = min(
            len(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ else threads_configured,
            PERCOLATOR_MAX_THREADS,
        )
        python = Path(sys.executable)
        if config.workflow.stages.search_slices is not None:
            python = slice_array_python(
                execution_root / "slice_array",
                config.msfragger.slice_ram_gb,
                {**OmegaConf.to_container(config.workflow.executor), "folder": str(stage / "slices" / "%j")},
                OmegaConf.to_container(config.workflow.stages.search_slices),
            )
        runtime = FragPipeRuntime(
            Path(config.tools.fragpipe),
            Path(config.tools.tools_folder),
            Path(config.tools.java_home),
            python,
            ram_gb,
            threads,
        )
        workflow = _search_workflow(config, stage)
        command = fragpipe_command(runtime, workflow, Path(manifest), stage)
        environment = fragpipe_environment(Path(config.tools.java_home), stage, execution_root)
        with (stage / "fragpipe.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=stage, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
        completed = {
            "status": "complete",
            "inputs": {name: str(path) for name, path in input_paths(config).items()},
            "execution_inputs": execution_inputs,
            "execution_inputs_retained": scratch_root is None,
            "outputs": {
                "search_manifest": str(stage / "search.fp-manifest"),
                "workflow": str(workflow),
                "parameters": str(stage / "fragger.params"),
            },
            "command": command,
        }
        dict2json(completed, str(stage / "COMPLETE.json"))
        return completed


def run_dda_search(config: DictConfig, *, scratch_root: Path | None = None) -> dict:
    """Run one prepared FragPipe search on private acquisition copies or links.

    Parameters
    ----------
    config : DictConfig
        Target/decoy FASTA, FragPipe workflow, acquisition manifest, tools and resources.
    scratch_root : Path or None
        Existing directory for temporary acquisition copies and working files.
        Without it, the search links to the acquisitions from its output directory.

    Returns
    -------
    dict
        Configured input paths and search output paths.
    """
    resolved = validate_dda_search_inputs(config)
    scratch_root = None if scratch_root is None else scratch_root.expanduser().resolve()
    return _execute_search(resolved, scratch_root=scratch_root)


def read_dda_files(config: DictConfig) -> list[Path]:
    """Read DDA acquisitions from a direct list or a two-column CSV file.

    Parameters
    ----------
    config : DictConfig
        ``paths.dda_files`` contains acquisition paths or a CSV with a header
        followed by sample names and acquisition paths.

    Returns
    -------
    list of Path
        Acquisitions in the configured order.
    """
    acquisitions = search.read_acquisition_files(config.paths.dda_files)
    if len({path.stem for path in acquisitions}) != len(acquisitions):
        raise ValueError("DDA acquisition stems must be unique for MSFragger output files")
    return acquisitions


def _search_stage_inputs(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> list[Path]:
    output = Path(config.paths.output_dir)
    for name in SEARCH_STAGE_DIRECTORIES:
        if (output / name).exists():
            raise FileExistsError(f"Search stage directory already exists: {output / name}")
    acquisitions = read_dda_files(config)
    _search_resources(config)
    template = Path(config.msfragger.workflow_template)
    required = [
        *(("DDA acquisition", path) for path in acquisitions),
        ("FragPipe executable", Path(config.tools.fragpipe)),
        ("FragPipe workflow template", template),
    ]
    if DDASearchStep.EXTEND_FASTA not in steps:
        required.append(("extended FASTA", output / "extended.fasta"))
    search.require_files(required)
    _check_workflow_fields(fragpipe_workflow_settings(config, output / "search_inputs" / "target_decoy.faa"))
    return acquisitions


def validate_selected_steps(config: DictConfig, steps: tuple[DDASearchStep, ...]) -> tuple[list[Path], list[Path]]:
    """Check inputs that the selected earlier stages will not produce.

    The search stage also checks its FragPipe workflow and refuses existing
    stage directories, so a bad template or a rerun fails before submission.

    Parameters
    ----------
    config : DictConfig
        Paths, tools, filtering settings, executor and per-stage SLURM parameters.
    steps : tuple of DDASearchStep
        Stages selected for submission.

    Returns
    -------
    tuple of lists of Path
        Inference HDF files and DDA acquisitions.
    """
    required, hdf_files = search.shared_stage_inputs(config, steps)
    search.require_files(required)
    acquisitions = []
    if DDASearchStep.SEARCH in steps:
        acquisitions = _search_stage_inputs(config, steps)
    elif DDASearchStep.ANALYSIS in steps:
        find_psm_reports(Path(config.paths.output_dir) / "search")
    return hdf_files, acquisitions


def prepare_target_decoys(source: Path, destination: Path) -> None:
    """Write every target followed by its decoy.

    Reference proteins are reversed whole. Appended AlphaNovo peptides are reversed
    except for their C-terminal residue: whole reversal would move a tryptic peptide's
    K or R to the N terminus, so its decoy would no longer look like a tryptic target.
    A peptide decoy that is I/L-equivalent to an appended target is dropped.

    Parameters
    ----------
    source : Path
        Target FASTA with reference proteins and appended ``a|`` peptides.
    destination : Path
        Target/decoy FASTA to create, with ``rev_`` decoy accessions.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.cli.dda_search import prepare_target_decoys
    >>> directory = Path(tempfile.mkdtemp())
    >>> _ = (directory / "targets.faa").write_text(">sp|P1|ONE\\nMPEPTIDEK\\n>a|alphanovo_1\\nACDEK\\n")
    >>> prepare_target_decoys(directory / "targets.faa", directory / "target_decoy.faa")
    >>> print((directory / "target_decoy.faa").read_text(), end="")
    >sp|P1|ONE
    MPEPTIDEK
    >rev_sp|P1|ONE
    KEDITPEPM
    >a|alphanovo_1
    ACDEK
    >rev_a|alphanovo_1
    EDCAK
    """
    appended = {
        normalize_peptide_sequence(sequence)
        for header, sequence in read_fasta_records(source)
        if header.startswith(APPENDED_PREFIX)
    }
    with destination.open("x", encoding="utf-8") as handle:
        for header, sequence in read_fasta_records(source):
            handle.write(f">{header}\n{sequence}\n")
            is_appended = header.startswith(APPENDED_PREFIX)
            decoy = fasta.reverse(sequence, keep_cterm=is_appended)
            if not (is_appended and normalize_peptide_sequence(decoy) in appended):
                handle.write(f">{DECOY_PREFIX}{header}\n{decoy}\n")


def fragpipe_workflow_settings(config: DictConfig, database: Path) -> dict[str, str]:
    """Combine the FragPipe workflow template, overrides, database and slice count.

    Parameters
    ----------
    config : DictConfig
        MSFragger template path, workflow overrides and database slice count.
    database : Path
        Target/decoy FASTA for this search batch.

    Returns
    -------
    dict of str to str
        Workflow fields in template order, overridden fields replaced.
    """
    settings = workflow_fields(Path(config.msfragger.workflow_template).read_text(encoding="utf-8"))
    settings.update({key: str(value) for key, value in config.msfragger.workflow_overrides.items()})
    settings.update(
        {"database.db-path": str(database), "msfragger.misc.slice-db": str(config.msfragger.database_slices)}
    )
    return settings


def prepare_fragpipe_workflow(config: DictConfig, database: Path, workflow: Path) -> None:
    """Write the search settings with this batch's database and slice count.

    Parameters
    ----------
    config : DictConfig
        MSFragger template path, workflow overrides and database slice count.
    database : Path
        Target/decoy FASTA for this search batch.
    workflow : Path
        FragPipe workflow to create.
    """
    settings = fragpipe_workflow_settings(config, database)
    workflow.write_text("".join(f"{key}={value}\n" for key, value in settings.items()))


def prepare_search_inputs(config: DictConfig, acquisitions: list[Path], targets: Path) -> DictConfig:
    """Prepare decoys, workflow and acquisition manifest for the search stage.

    Parameters
    ----------
    config : DictConfig
        Output directory, FragPipe workflow settings and tools.
    acquisitions : list of Path
        DDA files belonging to this independent search batch.
    targets : Path
        Target FASTA to search, such as the extended FASTA or a reference-only FASTA.

    Returns
    -------
    DictConfig
        Search configuration with explicit prepared input paths.
    """
    root = Path(config.paths.output_dir)
    directory = root / "search_inputs"
    directory.mkdir(parents=True, exist_ok=False)
    database = directory / "target_decoy.faa"
    prepare_target_decoys(targets, database)
    workflow = directory / "search.workflow"
    prepare_fragpipe_workflow(config, database, workflow)
    manifest = directory / "search.fp-manifest"
    write_fragpipe_manifest(acquisitions, config.msfragger.experiment, manifest)
    prepared = cast("DictConfig", OmegaConf.create(OmegaConf.to_container(config, resolve=True)))
    prepared.paths.target_decoy_fasta = str(database.resolve())
    prepared.paths.fragpipe_workflow = str(workflow.resolve())
    prepared.paths.fragpipe_manifest = str(manifest.resolve())
    prepared.paths.output_dir = str((root / "search").resolve())
    return prepared


def _run_search_job(config: DictConfig, acquisitions: list[Path]) -> None:
    prepared = prepare_search_inputs(config, acquisitions, Path(config.paths.output_dir) / "extended.fasta")
    scratch_root = None if config.paths.scratch_root is None else Path(config.paths.scratch_root)
    run_dda_search(prepared, scratch_root=scratch_root)


def find_psm_reports(search_dir: Path) -> list[Path]:
    """Find the Philosopher PSM reports written under a DDA search directory.

    Parameters
    ----------
    search_dir : Path
        Search output directory.

    Returns
    -------
    list of Path
        Sorted ``psm.tsv`` paths.

    Raises
    ------
    FileNotFoundError
        If the directory contains no report.
    """
    reports = sorted(search_dir.rglob("psm.tsv"))
    if not reports:
        raise FileNotFoundError(f"No peptide-spectrum match report under {search_dir}")
    return reports


def analyze_dda_reports(search_dir: Path, output_path: Path) -> None:
    """Count accepted target PSMs and peptides, and those credited to AlphaNovo alone.

    A PSM is AlphaNovo-only when every target protein it maps to is appended. A peptide sequence
    is AlphaNovo-only when none of its accepted PSMs is credited to the reference.

    Parameters
    ----------
    search_dir : Path
        Search output containing Philosopher ``psm.tsv`` reports.
    output_path : Path
        Destination for a short text summary. Counts use reported probability
        at least 0.99 and distinguish PSMs from I/L-equivalent peptide sequences.

    Raises
    ------
    ValueError
        If a reported probability is missing, nonfinite or outside [0, 1].
    """
    reports = find_psm_reports(search_dir)
    psm_count = alphanovo_psm_count = 0
    peptides, reference_peptides = set(), set()
    for match, targets in iter_accepted_psms(reports, ["Peptide"]):
        sequence = normalize_peptide_sequence(match["Peptide"])
        psm_count += 1
        peptides.add(sequence)
        if appended_only(targets):
            alphanovo_psm_count += 1
        else:
            reference_peptides.add(sequence)
    output_path.write_text(
        "\n".join(
            (
                "DDA Search Report",
                f"Search directory: {search_dir}",
                f"Accepted target PSMs (reported probability >= {ACCEPT_PROBABILITY}): {psm_count:,}",
                f"Distinct peptide sequences (I/L equivalent): {len(peptides):,}",
                f"AlphaNovo-only PSMs (every target protein appended): {alphanovo_psm_count:,}",
                "Distinct AlphaNovo-only peptide sequences (I/L equivalent, no accepted PSM credited to the "
                f"reference): {len(peptides - reference_peptides):,}",
            )
        )
        + "\n"
    )


def _run_analysis_job(config: DictConfig) -> None:
    output = Path(config.paths.output_dir)
    analyze_dda_reports(output / "search", output / "dda_search_report.txt")


def submit_dda_search_pipeline(config: DictConfig, repository_root: Path) -> dict[str, str]:
    """Submit the selected DDA stages with per-stage resources and dependencies.

    Parameters
    ----------
    config : DictConfig
        Dataset paths, filtering settings, MSFragger setup and stage resources.
    repository_root : Path
        Working directory for inference.

    Returns
    -------
    dict of str to str
        Submitted stage names and SLURM job identifiers.
    """
    steps = search.select_steps(config, DDA_SEARCH_STEPS)
    hdf_files, acquisitions = validate_selected_steps(config, steps)
    stage_calls = {
        DDASearchStep.INFERENCE: (search.run_inference_job, [(repository_root, path) for path in hdf_files]),
        DDASearchStep.EXTEND_FASTA: (search.run_extend_fasta_job, ()),
        DDASearchStep.SEARCH: (_run_search_job, (acquisitions,)),
        DDASearchStep.ANALYSIS: (_run_analysis_job, ()),
    }
    return search.submit_stages(config, steps, stage_calls, "dda_search_submission.json")
