"""Submit every plasma cohort scheduler workflow with Submitit."""

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import submitit
import typer

from experiments.plasma.plasma_config import N_DONORS

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DATA = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data")
PROJECT_DATA = Path("/fs/pool/pool-mann-projects")
DEFAULT_CHECKPOINT = PROJECT_DATA / "Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt"
DEFAULT_PLASMA_HDF = PROJECT_DATA / "Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf"
DEFAULT_PREDICTIONS = (
    Path("/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope") / "predictions_joint_bidirectional_epoch08/plasma"
)
DEFAULT_DIA_COHORT = FIGURE_DATA / "dia_search/lab_cohort_jbd_epoch08_per_run"
DEFAULT_IG_MANIFEST = FIGURE_DATA / "peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv"
DEFAULT_REFERENCE_FASTA = (
    PROJECT_DATA
    / "Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output"
    / "20230606_Human_SwissProt_Isoforms_FASTA.fasta"
)
DEFAULT_WGS_PROJECT = PROJECT_DATA / "MaxZ"
DEFAULT_WGS_GENOME = DEFAULT_WGS_PROJECT / "MoCaSeq/ref/GRCh38.p14/GRCh38.p14.fna"
DEFAULT_WGS_VEP_DATA = DEFAULT_WGS_PROJECT / "MoCaSeq/ref/GRCh38.p14/VEP"
DEFAULT_WGS_HEADERS = DEFAULT_WGS_PROJECT / "MoCaSeq/data/fasta_headers.txt"
DEFAULT_WGS_CANONICAL = DEFAULT_WGS_PROJECT / "MoCaSeq/data/uniprotkb_human_AND_model_organism_9606_2025_05_13.fasta"
PANEL_ROOT = REPOSITORY_ROOT / "experiments/plasma/personal_proteome_panel"

INFERENCE_PARAMETERS: dict[str, object] = {
    "timeout_min": 240,
    "cpus_per_task": 8,
    "mem_gb": 64,
    "name": "plasma_inference",
    "slurm_partition": "p.hpcl91",
    "slurm_array_parallelism": 4,
    "slurm_gres": "gpu:h100:1",
    "slurm_additional_parameters": {"nice": "10000"},
}
DIA_SCHEDULER_PARAMETERS: dict[str, object] = {
    "timeout_min": 30,
    "cpus_per_task": 1,
    "mem_gb": 4,
    "name": "plasma_dia_submit",
    "slurm_partition": "p.hpcl94c",
}
POSTPROCESS_PARAMETERS: dict[str, object] = {
    "timeout_min": 960,
    "cpus_per_task": 18,
    "mem_gb": 200,
    "name": "plasma_postprocess",
    "slurm_partition": "p.hpcl94c",
}
AIRR_PARAMETERS: dict[str, object] = {
    "timeout_min": 60,
    "cpus_per_task": 18,
    "mem_gb": 64,
    "name": "airr_fasta_cohort",
    "slurm_partition": "p.hpcl94c",
}
WGS_VEP_PARAMETERS: dict[str, object] = {
    "timeout_min": 720,
    "cpus_per_task": 16,
    "mem_gb": 64,
    "name": "ppp_vep_maf",
    "slurm_partition": "p.hpcl94c",
}
WGS_FASTA_PARAMETERS: dict[str, object] = {
    "timeout_min": 240,
    "cpus_per_task": 4,
    "mem_gb": 16,
    "name": "ppp_fasta",
    "slurm_partition": "p.hpcl94c",
}
WGS_POSTPROCESS_PARAMETERS: dict[str, object] = {
    "timeout_min": 240,
    "cpus_per_task": 4,
    "mem_gb": 16,
    "name": "ppp_postprocess",
    "slurm_partition": "p.hpcl94c",
}
NULL_PARAMETERS: dict[str, object] = {
    "timeout_min": 240,
    "cpus_per_task": 8,
    "mem_gb": 200,
    "name": "plasma_promiscuity_null",
    "slurm_partition": "p.hpcl94c",
}
UNASSIGNED_PARAMETERS: dict[str, object] = {
    "timeout_min": 240,
    "cpus_per_task": 32,
    "mem_gb": 24,
    "name": "plasma_unassigned_peptide",
    "slurm_partition": "p.hpcl94c",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Paths consumed by the canonical pipeline."""

    repository_root: Path
    output_root: Path
    checkpoint: Path
    plasma_hdf: Path
    predictions: Path
    cohort: Path
    results: Path
    ig_fasta: Path
    contaminant_fasta: Path
    figure_output: Path


@dataclass(frozen=True)
class WgsConfig:
    """Paths passed to the three WGS workers."""

    repository_root: Path
    output_root: Path
    manifest: Path
    project_root: Path
    genome: Path
    vep_data: Path
    headers: Path
    canonical_fasta: Path
    pixi: Path
    uv: Path


@dataclass(frozen=True)
class NullConfig:
    """Inputs for the repertoire randomized-peptide control."""

    repository_root: Path
    output_root: Path
    search_dir: Path
    ig_manifest: Path
    predictions: Path
    out_dir: Path
    replicates: int
    seed: int


@dataclass(frozen=True)
class UnassignedConfig:
    """Inputs for the optional unassigned-peptide analysis."""

    repository_root: Path
    output_root: Path
    origins: Path
    search_dir: Path
    reference_fasta: Path
    ig_manifest: Path
    database_dir: Path
    sequence_match_dir: Path
    origin: str


ExecutorFactory = Callable[[Path, dict[str, object], tuple[str, ...]], Any]
CommandRunner = Callable[[Sequence[str], Path, Mapping[str, str] | None], None]
WorkerRunner = Callable[[Path, Path, Mapping[str, str]], None]
OutputRunner = Callable[[Sequence[str], Path, Path, Mapping[str, str] | None], None]


def _slurm_executor(
    folder: Path,
    parameters: dict[str, object],
    dependencies: tuple[str, ...] = (),
) -> submitit.AutoExecutor:
    """Create one explicitly configured executor."""
    folder.mkdir(parents=True, exist_ok=True)
    executor = submitit.AutoExecutor(cluster="slurm", folder=folder, slurm_max_num_timeout=0)
    resolved_parameters = dict(parameters)
    if dependencies:
        resolved_parameters["slurm_dependency"] = f"afterok:{':'.join(dependencies)}"
    executor.update_parameters(**resolved_parameters)
    return executor


def _python_command(arguments: Sequence[str], repository_root: Path) -> list[str]:
    if not arguments:
        raise ValueError("a Python entry point is required")
    entry_point, *entry_arguments = arguments
    if entry_point.endswith(".py"):
        return [sys.executable, str(repository_root / entry_point), *entry_arguments]
    return [sys.executable, "-m", entry_point, *entry_arguments]


def _run_python(
    arguments: Sequence[str],
    repository_root: Path,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Run an existing repository Python entry point in a scheduled job."""
    subprocess.run(  # noqa: S603 - only fixed repository Python entry points run, never a shell.
        _python_command(arguments, repository_root),
        check=True,
        cwd=repository_root,
        env=os.environ | dict(environment or {}),
    )


def _run_python_to_file(
    arguments: Sequence[str],
    repository_root: Path,
    output_path: Path,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Write one existing Python CLI's standard output to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        subprocess.run(  # noqa: S603 - only fixed repository Python entry points run, never a shell.
            _python_command(arguments, repository_root),
            check=True,
            cwd=repository_root,
            env=os.environ | dict(environment or {}),
            stdout=output,
        )


def _run_worker(script: Path, repository_root: Path, environment: Mapping[str, str]) -> None:
    """Run one fixed sequential WGS worker."""
    subprocess.run(  # noqa: S603 - the launcher selects a fixed repository worker.
        [str(script)],
        check=True,
        cwd=repository_root,
        env=os.environ | dict(environment),
    )


def _base_job_id(job: object) -> str:
    job_id = str(getattr(job, "job_id", "")).split("_", maxsplit=1)[0]
    if not job_id:
        raise RuntimeError("Submitit returned a job without an id")
    return job_id


def _environment_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default))


def run_inference(
    config: PipelineConfig,
    hdf_path: Path,
    command_runner: CommandRunner = _run_python,
) -> None:
    """Run the existing inference CLI for one donor."""
    config.predictions.mkdir(parents=True, exist_ok=True)
    command_runner(
        (
            "scripts/inference.py",
            f"inference.model.checkpoint={config.checkpoint}",
            f"inference.peak_path={hdf_path}",
            f"inference.output_path={config.predictions}",
            "inference.save_speclib=true",
            "model.n_beams=10",
            "model.precursor_encoding.encoder_pseudo_peak_charge2=true",
            "training.multi_objective.enabled=true",
            "data.dataset_type=in_memory",
            "loaders=h100",
            "compute.n_workers=0",
        ),
        config.repository_root,
        {"PYTHONUNBUFFERED": "1", "HYDRA_FULL_ERROR": "1"},
    )
    (config.predictions / f"{hdf_path.stem}.hdf").unlink(missing_ok=True)


def _analysis_dependencies(config: PipelineConfig) -> tuple[str, ...]:
    donor_record = json.loads((config.cohort / "batch_submission.json").read_text(encoding="utf-8"))
    donor_jobs = donor_record.get("job_ids_by_donor")
    if not isinstance(donor_jobs, dict) or len(donor_jobs) != N_DONORS:
        raise ValueError(f"expected {N_DONORS} donor DIA submissions, found {len(donor_jobs or {})}")
    dependencies: list[str] = []
    for donor, stages in sorted(donor_jobs.items()):
        if not isinstance(stages, dict) or not stages.get("analysis"):
            raise ValueError(f"donor {donor} has no DIA analysis job")
        dependencies.append(str(stages["analysis"]))
    combined_record = json.loads(
        (config.cohort / "combined" / "dia_search_submission.json").read_text(encoding="utf-8")
    )
    combined_job = combined_record.get("job_ids", {}).get("analysis")
    if not combined_job:
        raise ValueError("combined DIA search has no analysis job")
    dependencies.append(str(combined_job))
    return tuple(dependencies)


def schedule_dia_and_postprocess(
    config: PipelineConfig,
    executor_factory: ExecutorFactory | None = None,
    command_runner: CommandRunner = _run_python,
) -> str:
    """Submit donor and combined DIA searches, then their dependent postprocessing job."""
    prepared = config.cohort / "prepared_predictions"
    commands = (
        (
            "experiments.plasma.cohort_dia_search",
            "prepare",
            "--predictions-dir",
            str(config.predictions),
            "--prepared-dir",
            str(prepared),
        ),
        (
            "experiments.plasma.cohort_dia_search",
            "manifest",
            "--predictions-dir",
            str(prepared),
            "--cohort-root",
            str(config.cohort),
        ),
        ("experiments.plasma.cohort_dia_search", "submit", "--cohort-root", str(config.cohort)),
        (
            "scripts/dia_search.py",
            "dia_search/dataset=lab_cohort_tryptic",
            "workflow.from_stage=extend_fasta",
            f"paths.predictions=[{prepared}/*_predictions.csv]",
            f"paths.output_dir={config.cohort / 'combined'}",
            "speclib.min_len=9",
        ),
    )
    for command in commands:
        command_runner(command, config.repository_root, {"PYTHONUNBUFFERED": "1", "HYDRA_FULL_ERROR": "1"})
    factory = executor_factory or _slurm_executor
    executor = factory(
        config.output_root / "logs/postprocess/%j",
        POSTPROCESS_PARAMETERS,
        _analysis_dependencies(config),
    )
    return _base_job_id(executor.submit(run_postprocess, config))


def run_postprocess(
    config: PipelineConfig,
    command_runner: CommandRunner = _run_python,
) -> None:
    """Run the six BCR stages and Figure 4 in order."""
    results = str(config.results)
    commands = (
        (
            "experiments.plasma.bcr.01_aggregate_predictions",
            "--cohort-manifest",
            str(config.cohort / "cohort_manifest.tsv"),
            "--results-dir",
            results,
        ),
        ("experiments.plasma.bcr.02_classify_reference", "--results-dir", results),
        (
            "experiments.plasma.bcr.03_select_candidates",
            "--results-dir",
            results,
            "--dia-confirmed-root",
            str(config.cohort),
        ),
        (
            "experiments.plasma.bcr.04_match_repertoires",
            "--candidates",
            str(config.results / "dia_confirmed_candidates.parquet"),
            "--ig-fasta-dir",
            str(config.ig_fasta),
            "--contaminant-fasta",
            str(config.contaminant_fasta),
            "--results-dir",
            results,
            "--workers",
            os.environ.get("SLURM_CPUS_PER_TASK", "18"),
        ),
        ("experiments.plasma.bcr.05_place_regions", "--results-dir", results),
        (
            "experiments.plasma.bcr.06_compare_germline",
            "--results-dir",
            results,
            "--ig-fasta-dir",
            str(config.ig_fasta),
        ),
        (
            "experiments.plasma.panels.figure4",
            "--data-root",
            str(config.cohort),
            "--results-dir",
            results,
            "--ig-fasta-dir",
            str(config.ig_fasta),
            "--out-dir",
            str(config.figure_output),
        ),
    )
    environment = {"PLASMA_BCR_IG_FASTA_DIR": str(config.ig_fasta), "PLASMA_BCR_RESULTS_DIR": results}
    for command in commands:
        command_runner(command, config.repository_root, environment)


def pipeline_config(output_root: Path | None = None) -> PipelineConfig:
    """Resolve canonical paths, retaining the previous environment overrides."""
    resolved_output = output_root or _environment_path("OUT_ROOT", REPOSITORY_ROOT / "runs/personal_proteome")
    publication_root = resolved_output / "publications"
    return PipelineConfig(
        repository_root=REPOSITORY_ROOT,
        output_root=resolved_output,
        checkpoint=_environment_path("CKPT", DEFAULT_CHECKPOINT),
        plasma_hdf=_environment_path("PLASMA_HDF", DEFAULT_PLASMA_HDF),
        predictions=_environment_path("PREDICTIONS", DEFAULT_PREDICTIONS),
        cohort=_environment_path("COHORT", FIGURE_DATA / "dia_search/lab_cohort_joint_bidirectional_epoch08"),
        results=_environment_path("RESULTS", publication_root / "results"),
        ig_fasta=_environment_path("IG_FASTA", FIGURE_DATA / "plasma_bcr/ig_fasta_fulldepth/sequence_aa/current"),
        contaminant_fasta=_environment_path(
            "CONTAMINANT_FASTA", publication_root / "unassigned_peptides/thisp_contaminant.fasta"
        ),
        figure_output=_environment_path("RUN_ROOT", publication_root / "figures"),
    )


def submit_pipeline(
    config: PipelineConfig,
    executor_factory: ExecutorFactory | None = None,
) -> dict[str, str]:
    """Submit inference and its dependent DIA scheduler."""
    hdf_files = sorted(config.plasma_hdf.glob("*.hdf"))
    if len(hdf_files) != N_DONORS:
        raise ValueError(f"expected {N_DONORS} plasma HDF files in {config.plasma_hdf}, found {len(hdf_files)}")
    for directory in (config.output_root, config.results, config.figure_output):
        directory.mkdir(parents=True, exist_ok=True)
    factory = executor_factory or _slurm_executor
    inference_executor = factory(config.output_root / "logs/inference/%j", INFERENCE_PARAMETERS, ())
    inference_jobs = inference_executor.map_array(run_inference, [config] * N_DONORS, hdf_files)
    if len(inference_jobs) != N_DONORS:
        raise RuntimeError(f"Submitit returned {len(inference_jobs)} inference jobs, expected {N_DONORS}")
    inference_job_id = _base_job_id(inference_jobs[0])
    scheduler_executor = factory(
        config.output_root / "logs/dia_scheduler/%j",
        DIA_SCHEDULER_PARAMETERS,
        (inference_job_id,),
    )
    scheduler_job_id = _base_job_id(scheduler_executor.submit(schedule_dia_and_postprocess, config))
    return {"inference": inference_job_id, "dia_scheduler": scheduler_job_id}


def run_airr_build(
    repository_root: Path,
    airr_dir: Path,
    out_dir: Path,
    sequence_field: str,
    command_runner: CommandRunner = _run_python,
) -> None:
    """Build the complete AIRR cohort with the existing CLI."""
    command_runner(
        (
            "experiments.plasma.airr_to_fasta",
            "build-cohort",
            "--airr-dir",
            str(airr_dir),
            "--out-dir",
            str(out_dir),
            "--sequence-field",
            sequence_field,
            "--workers",
            os.environ.get("SLURM_CPUS_PER_TASK", "18"),
        ),
        repository_root,
        {"PYTHONUNBUFFERED": "1"},
    )


def submit_airr(  # noqa: PLR0913
    repository_root: Path,
    output_root: Path,
    airr_dir: Path,
    out_dir: Path,
    sequence_field: str,
    executor_factory: ExecutorFactory | None = None,
) -> str:
    """Submit one complete AIRR-to-FASTA cohort build."""
    factory = executor_factory or _slurm_executor
    executor = factory(output_root / "logs/airr/%j", AIRR_PARAMETERS, ())
    return _base_job_id(executor.submit(run_airr_build, repository_root, airr_dir, out_dir, sequence_field))


def wgs_config(  # noqa: PLR0913
    output_root: Path,
    manifest: Path | None = None,
    project_root: Path = DEFAULT_WGS_PROJECT,
    genome: Path = DEFAULT_WGS_GENOME,
    vep_data: Path = DEFAULT_WGS_VEP_DATA,
    headers: Path = DEFAULT_WGS_HEADERS,
    canonical_fasta: Path = DEFAULT_WGS_CANONICAL,
    pixi: Path = Path.home() / ".local/bin/pixi",
    uv: Path = Path.home() / ".local/bin/uv",
) -> WgsConfig:
    """Resolve paths passed to every WGS worker."""
    return WgsConfig(
        repository_root=REPOSITORY_ROOT,
        output_root=output_root,
        manifest=manifest or output_root / "samples.txt",
        project_root=project_root,
        genome=genome,
        vep_data=vep_data,
        headers=headers,
        canonical_fasta=canonical_fasta,
        pixi=pixi,
        uv=uv,
    )


def _wgs_environment(config: WgsConfig, sample: str | None = None) -> dict[str, str]:
    environment = {
        "OUT_ROOT": str(config.output_root),
        "MANIFEST": str(config.manifest),
        "PROJECT_ROOT": str(config.project_root),
        "GENOME": str(config.genome),
        "VEP_DATA": str(config.vep_data),
        "HEADERS": str(config.headers),
        "CANONICAL_FASTA": str(config.canonical_fasta),
        "PIXI": str(config.pixi),
        "UV": str(config.uv),
    }
    if sample is not None:
        environment["SAMPLE"] = sample
    return environment


def run_wgs_vep(config: WgsConfig, sample: str, worker_runner: WorkerRunner = _run_worker) -> None:
    """Run VEP and vcf2maf for one array member."""
    worker_runner(PANEL_ROOT / "01_vep_maf.sh", config.repository_root, _wgs_environment(config, sample))


def run_wgs_fasta(config: WgsConfig, worker_runner: WorkerRunner = _run_worker) -> None:
    """Build and merge mutated-protein FASTAs."""
    worker_runner(PANEL_ROOT / "02_build_fasta.sh", config.repository_root, _wgs_environment(config))


def run_wgs_postprocess(config: WgsConfig, worker_runner: WorkerRunner = _run_worker) -> None:
    """Build somatic FASTAs and search databases."""
    worker_runner(PANEL_ROOT / "03_postprocess.sh", config.repository_root, _wgs_environment(config))


def _manifest_samples(path: Path) -> tuple[str, ...]:
    samples = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(samples) != N_DONORS or len(set(samples)) != N_DONORS:
        raise ValueError(f"expected {N_DONORS} distinct WGS samples in {path}, found {len(samples)}")
    return samples


def submit_wgs(config: WgsConfig, executor_factory: ExecutorFactory | None = None) -> dict[str, str]:
    """Submit the 18-donor VEP array, FASTA build, and postprocessing chain."""
    samples = _manifest_samples(config.manifest)
    factory = executor_factory or _slurm_executor
    vep_executor = factory(config.output_root / "logs/wgs_vep/%j", WGS_VEP_PARAMETERS, ())
    vep_jobs = vep_executor.map_array(run_wgs_vep, [config] * N_DONORS, samples)
    if len(vep_jobs) != N_DONORS:
        raise RuntimeError(f"Submitit returned {len(vep_jobs)} WGS VEP jobs, expected {N_DONORS}")
    vep_job_id = _base_job_id(vep_jobs[0])
    fasta_executor = factory(
        config.output_root / "logs/wgs_fasta/%j",
        WGS_FASTA_PARAMETERS,
        (vep_job_id,),
    )
    fasta_job_id = _base_job_id(fasta_executor.submit(run_wgs_fasta, config))
    postprocess_executor = factory(
        config.output_root / "logs/wgs_postprocess/%j",
        WGS_POSTPROCESS_PARAMETERS,
        (fasta_job_id,),
    )
    postprocess_job_id = _base_job_id(postprocess_executor.submit(run_wgs_postprocess, config))
    return {"vep": vep_job_id, "fasta": fasta_job_id, "postprocess": postprocess_job_id}


def run_repertoire_null(config: NullConfig, command_runner: CommandRunner = _run_python) -> None:
    """Run the repertoire randomized-peptide control."""
    if config.out_dir.exists():
        raise FileExistsError(f"output directory already exists: {config.out_dir}")
    command_runner(
        (
            "experiments.plasma.ig_promiscuity_null",
            "run",
            "--search-dir",
            str(config.search_dir),
            "--ig-manifest",
            str(config.ig_manifest),
            "--predictions-dir",
            str(config.predictions),
            "--out-dir",
            str(config.out_dir),
            "--replicates",
            str(config.replicates),
            "--seed",
            str(config.seed),
        ),
        config.repository_root,
        {"PYTHONUNBUFFERED": "1"},
    )


def submit_null(config: NullConfig, executor_factory: ExecutorFactory | None = None) -> str:
    """Submit the repertoire randomized-peptide control."""
    factory = executor_factory or _slurm_executor
    executor = factory(config.output_root / "logs/null/%j", NULL_PARAMETERS, ())
    return _base_job_id(executor.submit(run_repertoire_null, config))


UNASSIGNED_DATABASES: tuple[tuple[str, str], ...] = (
    ("contaminant_uniprot", "contaminants.fasta"),
    ("contaminant_curated", "thisp_contaminant.fasta"),
    ("ig_germline:nt", "ig_germline_nt.fasta"),
    ("isoform_chess", "chess.protein.fa"),
    ("ncorf_nuorfdb", "nuorfdb.fasta"),
    ("observed_plasma", "apd_plasma.fasta"),
)


def run_unassigned(
    config: UnassignedConfig,
    command_runner: CommandRunner = _run_python,
    output_runner: OutputRunner = _run_python_to_file,
) -> None:
    """Run the optional unassigned-peptide measurement and report."""
    if config.sequence_match_dir.exists():
        raise FileExistsError(f"output directory already exists: {config.sequence_match_dir}")
    missing = [
        name
        for _, name in UNASSIGNED_DATABASES
        if not (config.database_dir / name).is_file() or (config.database_dir / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(f"missing unassigned-peptide databases: {', '.join(missing)}")
    source_arguments = tuple(
        item for source, name in UNASSIGNED_DATABASES for item in ("--source", f"{source}={config.database_dir / name}")
    )
    command_runner(
        (
            "experiments.plasma.unassigned_peptides",
            "sequence-matches",
            "--origins",
            str(config.origins),
            "--search-dir",
            str(config.search_dir),
            "--reference-fasta",
            str(config.reference_fasta),
            "--ig-manifest",
            str(config.ig_manifest),
            *source_arguments,
            "--out-dir",
            str(config.sequence_match_dir),
            "--origin",
            config.origin,
        ),
        config.repository_root,
        {"PYTHONUNBUFFERED": "1"},
    )
    output_runner(
        ("experiments.plasma.unassigned_peptides", "report", "--in-dir", str(config.sequence_match_dir)),
        config.repository_root,
        config.sequence_match_dir / "report.txt",
        {"PYTHONUNBUFFERED": "1"},
    )


def submit_unassigned(config: UnassignedConfig, executor_factory: ExecutorFactory | None = None) -> str:
    """Submit the optional unassigned-peptide analysis."""
    factory = executor_factory or _slurm_executor
    executor = factory(config.output_root / "logs/unassigned/%j", UNASSIGNED_PARAMETERS, ())
    return _base_job_id(executor.submit(run_unassigned, config))


@app.command()
def canonical(
    output_root: Path | None = typer.Option(None, envvar="OUT_ROOT", help="Root for logs and publications."),
) -> None:
    """Submit inference, DIA searches, six BCR stages, and Figure 4."""
    config = pipeline_config(output_root)
    job_ids = submit_pipeline(config)
    typer.echo(f"inference={job_ids['inference']} dia-scheduler={job_ids['dia_scheduler']}")
    typer.echo(f"cohort={config.cohort} results={config.results}")


@app.command()
def airr(
    output_root: Path = typer.Option(REPOSITORY_ROOT / "runs/personal_proteome", envvar="OUT_ROOT"),
    airr_dir: Path = typer.Option(FIGURE_DATA / "plasma_bcr/igblast_fulldepth", envvar="AIRR_DIR"),
    out_dir: Path | None = typer.Option(None, envvar="IG_FASTA_OUT"),
    sequence_field: str = typer.Option("sequence_aa", envvar="FIELD"),
) -> None:
    """Submit the complete AIRR-to-FASTA cohort build."""
    resolved_out = out_dir or FIGURE_DATA / "plasma_bcr/ig_fasta_fulldepth" / sequence_field
    job_id = submit_airr(REPOSITORY_ROOT, output_root, airr_dir, resolved_out, sequence_field)
    typer.echo(f"airr={job_id} out={resolved_out}")


@app.command()
def wgs(  # noqa: PLR0913
    output_root: Path = typer.Option(REPOSITORY_ROOT / "runs/personal_proteome", envvar="OUT_ROOT"),
    manifest: Path | None = typer.Option(None, envvar="MANIFEST"),
    project_root: Path = typer.Option(DEFAULT_WGS_PROJECT, envvar="PROJECT_ROOT"),
    genome: Path = typer.Option(DEFAULT_WGS_GENOME, envvar="GENOME"),
    vep_data: Path = typer.Option(DEFAULT_WGS_VEP_DATA, envvar="VEP_DATA"),
    headers: Path = typer.Option(DEFAULT_WGS_HEADERS, envvar="HEADERS"),
    canonical_fasta: Path = typer.Option(DEFAULT_WGS_CANONICAL, envvar="CANONICAL_FASTA"),
    pixi: Path = typer.Option(Path.home() / ".local/bin/pixi", envvar="PIXI"),
    uv: Path = typer.Option(Path.home() / ".local/bin/uv", envvar="UV"),
) -> None:
    """Submit the WGS VEP array and its two dependent stages."""
    config = wgs_config(output_root, manifest, project_root, genome, vep_data, headers, canonical_fasta, pixi, uv)
    job_ids = submit_wgs(config)
    typer.echo(f"vep={job_ids['vep']} fasta={job_ids['fasta']} postprocess={job_ids['postprocess']}")


@app.command("null")
def null_control(  # noqa: PLR0913
    output_root: Path = typer.Option(REPOSITORY_ROOT / "runs/personal_proteome", envvar="OUT_ROOT"),
    cohort: Path = typer.Option(DEFAULT_DIA_COHORT, envvar="COHORT"),
    ig_manifest: Path = typer.Option(DEFAULT_IG_MANIFEST, envvar="IG_MANIFEST"),
    predictions: Path = typer.Option(DEFAULT_PREDICTIONS, envvar="PREDICTIONS"),
    out_dir: Path | None = typer.Option(None, envvar="NULL_OUT_DIR"),
    replicates: int = typer.Option(10, min=1, envvar="REPLICATES"),
    seed: int = typer.Option(12345, envvar="SEED"),
) -> None:
    """Submit the repertoire randomized-peptide control."""
    config = NullConfig(
        repository_root=REPOSITORY_ROOT,
        output_root=output_root,
        search_dir=cohort / "combined_search_diann",
        ig_manifest=ig_manifest,
        predictions=predictions,
        out_dir=out_dir or cohort / "ig_promiscuity_null",
        replicates=replicates,
        seed=seed,
    )
    job_id = submit_null(config)
    typer.echo(f"null={job_id} out={config.out_dir}")


@app.command()
def unassigned(  # noqa: PLR0913
    output_root: Path = typer.Option(REPOSITORY_ROOT / "runs/personal_proteome", envvar="OUT_ROOT"),
    cohort: Path = typer.Option(DEFAULT_DIA_COHORT, envvar="COHORT_ROOT"),
    reference_fasta: Path = typer.Option(DEFAULT_REFERENCE_FASTA, envvar="REFERENCE_FASTA"),
    ig_manifest: Path = typer.Option(DEFAULT_IG_MANIFEST, envvar="IG_MANIFEST"),
    database_dir: Path | None = typer.Option(None, envvar="UNASSIGNED_DB"),
    sequence_match_dir: Path | None = typer.Option(None, envvar="SEQUENCE_MATCH_DIR"),
    origin: str = typer.Option("unassigned", envvar="ORIGIN"),
) -> None:
    """Submit the optional unassigned-peptide analysis."""
    publication_root = output_root / "publications"
    resolved_database_dir = database_dir or publication_root / "unassigned_peptides"
    config = UnassignedConfig(
        repository_root=REPOSITORY_ROOT,
        output_root=output_root,
        origins=cohort / "personal_origins/peptide_origins.tsv",
        search_dir=cohort / "combined_search_diann",
        reference_fasta=reference_fasta,
        ig_manifest=ig_manifest,
        database_dir=resolved_database_dir,
        sequence_match_dir=sequence_match_dir or resolved_database_dir / "sequence_matches",
        origin=origin,
    )
    job_id = submit_unassigned(config)
    typer.echo(f"unassigned={job_id} out={config.sequence_match_dir}")


if __name__ == "__main__":
    app()
