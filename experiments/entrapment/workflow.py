"""Validate and submit the enzyme-filtered cross-species entrapment workflows."""

import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import submitit
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dia_search import (
    select_steps,
    submit_dia_search_pipeline,
    validate_selected_steps,
    validate_static_inputs,
)
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import (
    DEFAULT_CONTAMINANT_FASTAS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PREDICTION_ROOT,
    DEFAULT_PROTEOME_DIR,
    MASS_EQUIV_MAX_SUBSTITUTIONS,
    _filter_options,
    _universe_screen_receipt,
    build_panel,
    validate_foreign_panel_inputs,
)
from experiments.entrapment.fdp_report import stack

PAIRS = (
    ("E_coli", "G_max"),
    ("O_cuniculus", "Halobacterium_sp"),
    ("Halobacterium_sp", "D_rerio"),
    ("D_rerio", "E_coli"),
    ("G_gallus", "D_radiodurans"),
    ("D_radiodurans", "Drosophila"),
    ("Drosophila", "G_tundricola"),
    ("G_tundricola", "P_tricornutum"),
    ("P_tricornutum", "O_cuniculus"),
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PANEL_PREFIX = "entrapment"
DEFAULT_INCLUDE_SHUFFLED = True
PANEL_BUILD_WORKERS = 4
PANEL_BUILD_CPUS = 4
PANEL_BUILD_MEM_GB = 64

app = typer.Typer(add_completion=False)


def _result_path(output_root: Path, panel_prefix: str) -> Path:
    return output_root / f"{panel_prefix}_fdp_stack.csv"


def output_specs(
    output_root: Path,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[tuple[str, str, Path]]:
    """Return the foreign and shuffled output specifications.

    Parameters
    ----------
    output_root : pathlib.Path
        Root of the entrapment experiment outputs.
    panel_prefix : str
        Directory prefix of the panel under each target, so a rebuilt panel generation is
        submitted from its own directories without disturbing an earlier one.
    include_shuffled : bool
        Include the shuffled-entrapment control of each target. A generation built for the
        foreign comparison alone has no shuffled directories to validate or submit.
    Returns
    -------
    list[tuple[str, str, pathlib.Path]]
        Target, entrapment label, and output directory for the selected runs.
    """
    specs: list[tuple[str, str, Path]] = []
    for target, entrap in PAIRS:
        specs.append((target, entrap, output_root / target / f"{panel_prefix}_{entrap}"))
        if include_shuffled:
            specs.append((target, "shuffled", output_root / target / f"{panel_prefix}_shuffled"))
    return specs


def build_all_panels(  # noqa: PLR0913
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[Path]:
    """Build every panel of a fresh generation.

    Parameters
    ----------
    output_root : pathlib.Path
        Destination for the entrapment panel directories.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during panel filtering.
    panel_prefix : str
        Directory prefix identifying this panel generation.
    prediction_root : pathlib.Path
        Existing root containing each species' prediction CSV.
    include_shuffled : bool
        Also build each target's shuffled-entrapment control.

    Returns
    -------
    list[pathlib.Path]
        Newly built panel directories in submission order.
    """
    specs = output_specs(output_root, panel_prefix, include_shuffled=include_shuffled)
    existing = [output_dir for _, _, output_dir in specs if output_dir.exists()]
    if existing:
        raise FileExistsError(f"Panel generation already exists: {', '.join(map(str, existing))}")
    missing = [path for path in contaminant_fastas if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing contaminant FASTAs: {', '.join(map(str, missing))}")
    if not proteome_dir.is_dir():
        raise FileNotFoundError(f"Missing proteome directory: {proteome_dir}")

    for target, entrap, _ in specs:
        if entrap != "shuffled":
            validate_foreign_panel_inputs(target, entrap, prediction_root, proteome_dir, contaminant_fastas)

    ordered = sorted(specs, key=lambda spec: spec[1] != "shuffled")
    with ProcessPoolExecutor(max_workers=PANEL_BUILD_WORKERS) as pool:
        futures = {
            pool.submit(
                build_panel,
                target,
                entrap,
                output_dir,
                prediction_root,
                proteome_dir,
                contaminant_fastas,
            ): (
                target,
                entrap,
            )
            for target, entrap, output_dir in ordered
        }
        for future in as_completed(futures):
            target, entrap = futures[future]
            future.result()
            logger.info("Built panel {} <- {}.", target, entrap)

    paths = [output_dir for _, _, output_dir in specs]
    logger.info("Built {} depth-{} entrapment panels.", len(paths), MASS_EQUIV_MAX_SUBSTITUTIONS)
    return paths


def _assert_filter_options(receipt: dict[str, object], context: str) -> None:
    options = receipt["options"]
    if not isinstance(options, dict):
        raise TypeError(f"{context} options are not a mapping")
    expected = asdict(_filter_options())
    if options != expected:
        raise ValueError(f"{context} filter options differ: {options}")


def _assert_universe_screen(receipt: dict[str, object], context: str) -> None:
    screen = receipt["target_universe_screen"]
    if not isinstance(screen, dict):
        raise TypeError(f"{context} target universe screen is not a mapping")
    expected = _universe_screen_receipt()
    if screen != expected:
        raise ValueError(f"{context} target universe screen differs: {screen}")


def _added_sequences(records: dict[str, str], marker: str) -> list[str]:
    return [normalize_peptide_sequence(sequence) for header, sequence in records.items() if marker in header]


def validate_output(target: str, entrap: str, output_dir: Path) -> dict[str, object]:  # noqa: C901, PLR0912, PLR0915
    """Validate one entrapment receipt and its two FASTA files.

    Parameters
    ----------
    target : str
        Target species label.
    entrap : str
        Foreign species label or ``shuffled``.
    output_dir : pathlib.Path
        Entrapment output directory.

    Returns
    -------
    dict[str, object]
        Parsed, validated entrapment receipt.
    """
    receipt_path = output_dir / "entrapment_sets.json"
    target_fasta = output_dir / "target_extended.fasta"
    extended_fasta = output_dir / "extended.fasta"
    for path in (receipt_path, target_fasta, extended_fasta):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty output: {path}")

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["target"] != target or receipt["entrap"] != entrap:
        raise ValueError(f"Receipt labels differ in {receipt_path}")

    target_peptides = list(map(normalize_peptide_sequence, receipt["T_A"]))
    entrapment_peptides = list(map(normalize_peptide_sequence, receipt["E_A"]))
    if len(target_peptides) != receipt["n_target"] or len(set(target_peptides)) != len(target_peptides):
        raise ValueError(f"Invalid target additions in {receipt_path}")
    if len(entrapment_peptides) != receipt["n_entrap"] or len(set(entrapment_peptides)) != len(entrapment_peptides):
        raise ValueError(f"Invalid entrapment additions in {receipt_path}")
    if set(target_peptides) & set(entrapment_peptides):
        raise ValueError(f"Target/entrapment overlap in {receipt_path}")
    expected_ratio = len(entrapment_peptides) / len(target_peptides)
    if not math.isclose(receipt["r"], expected_ratio, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"Incorrect entrapment ratio in {receipt_path}")

    _assert_filter_options(receipt["target_filter"], f"{target} target")
    _assert_universe_screen(receipt, f"{target} panel")
    if entrap == "shuffled":
        iterations = receipt["shuffle_filter_iterations"]
        if not iterations:
            raise ValueError(f"Missing shuffle filter audit in {receipt_path}")
        for iteration in iterations:
            _assert_filter_options(iteration["filter"], f"{target} shuffle iteration")
        pairs = [
            (normalize_peptide_sequence(left), normalize_peptide_sequence(right)) for left, right in receipt["pairs"]
        ]
        if pairs != list(zip(target_peptides, entrapment_peptides, strict=True)):
            raise ValueError(f"Pair mapping differs from T_A/E_A in {receipt_path}")
        dropped = receipt["dropped_unshufflable_targets"]
        appended = receipt["target_filter"]["stats"]["appended"]
        if len(target_peptides) + len(dropped) != appended:
            raise ValueError(f"Dropped-target accounting differs in {receipt_path}")
    else:
        _assert_filter_options(receipt["entrap_filter"], f"{target} foreign entrapment")
        if len(target_peptides) != receipt["target_filter"]["stats"]["appended"]:
            raise ValueError(f"Target filter count differs in {receipt_path}")
        if len(entrapment_peptides) > receipt["entrap_filter"]["stats"]["appended"]:
            raise ValueError(f"Entrapment selection exceeds filtered candidates in {receipt_path}")

    target_records = parse_fasta(target_fasta)
    extended_records = parse_fasta(extended_fasta)
    target_fasta_additions = _added_sequences(target_records, "|alphanovo_")
    extended_target_additions = _added_sequences(extended_records, "|alphanovo_")
    extended_entrapment_additions = _added_sequences(extended_records, "|entrap_")
    if target_fasta_additions != target_peptides or extended_target_additions != target_peptides:
        raise ValueError(f"Target FASTA additions differ from receipt in {output_dir}")
    if len(extended_entrapment_additions) != len(entrapment_peptides) or set(extended_entrapment_additions) != set(
        entrapment_peptides
    ):
        raise ValueError(f"Entrapment FASTA additions differ from receipt in {output_dir}")
    if _added_sequences(target_records, "|entrap_"):
        raise ValueError(f"Target-only FASTA contains entrapment records in {output_dir}")
    return receipt


def validate_all(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[dict[str, object]]:
    """Validate the selected enzyme-filtered entrapment outputs.

    Parameters
    ----------
    output_root : pathlib.Path
        Root of the entrapment experiment outputs.
    panel_prefix : str
        Directory prefix identifying the panel generation.
    include_shuffled : bool
        Validate each target's shuffled-entrapment control.

    Returns
    -------
    list[dict[str, object]]
        Validated receipts in submission order.
    """
    receipts = [
        validate_output(target, entrap, path)
        for target, entrap, path in output_specs(output_root, panel_prefix, include_shuffled=include_shuffled)
    ]
    logger.info("Validated {} entrapment outputs.", len(receipts))
    return receipts


DEFAULT_DATASET = "cross_species"


def compose_workflow_config(
    target: str,
    output_dir: Path,
    dataset: str,
    cpu_partition: str,
    extra_overrides: Sequence[str] = (),
) -> DictConfig:
    """Compose the ``dia_search`` config of one panel, starting at library generation.

    Parameters
    ----------
    target : str
        Target species.
    output_dir : pathlib.Path
        Panel directory.
    dataset : str
        ``dia_search/dataset`` profile.
    cpu_partition : str
        SLURM partition of the CPU stages.
    extra_overrides : Sequence[str]
        Further Hydra overrides, applied last.

    Returns
    -------
    omegaconf.DictConfig
        Composed configuration.
    """
    config_dir = REPOSITORY_ROOT / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(
            config_name="dia_search",
            overrides=[
                f"dia_search/dataset={dataset}",
                f"cross_species.species={target}",
                f"paths.output_dir={output_dir}",
                "workflow.from_stage=speclib",
                f"workflow.hardware.cpu_partition={cpu_partition}",
                *extra_overrides,
            ],
        )


def compose_workflow_configs(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    dataset: str = DEFAULT_DATASET,
    cpu_partition: str = "p.hpcl93",
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[tuple[Path, DictConfig]]:
    """Compose and preflight all DIA-NN workflow configurations.

    Parameters
    ----------
    output_root : pathlib.Path
        Root of the entrapment experiment outputs.
    dataset : str
        Cross-species dataset profile. Species metadata is composed separately.
    cpu_partition : str
        SLURM partition for the DIA-NN search and analysis stages.
    panel_prefix : str
        Directory prefix identifying the panel generation.
    include_shuffled : bool
        Include each target's shuffled-entrapment control.

    Returns
    -------
    list[tuple[pathlib.Path, omegaconf.DictConfig]]
        Output directories and resolved Hydra configurations.
    """
    configs: list[tuple[Path, DictConfig]] = []
    specs = output_specs(output_root, panel_prefix, include_shuffled=include_shuffled)
    for target, _, output_dir in specs:
        config = compose_workflow_config(target, output_dir, dataset, cpu_partition)
        validate_selected_steps(config, select_steps(config))
        configs.append((output_dir, config))
    logger.info("Preflight passed for {} DIA-NN workflows.", len(configs))
    return configs


@app.command("validate")
def validate_command(
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    dataset: str = typer.Option(DEFAULT_DATASET),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    include_shuffled: bool = typer.Option(  # noqa: FBT001
        default=DEFAULT_INCLUDE_SHUFFLED, help="Include each target's shuffled-entrapment control."
    ),
) -> None:
    """Validate receipts, FASTAs, and all DIA-NN preflight inputs."""
    validate_all(output_root, panel_prefix, include_shuffled=include_shuffled)
    compose_workflow_configs(
        output_root,
        dataset,
        cpu_partition,
        panel_prefix,
        include_shuffled=include_shuffled,
    )


def _run_fdp_reports(output_root: Path, panel_prefix: str, max_length: int | None) -> None:
    stack_path = _result_path(output_root, panel_prefix)
    panel_glob = f"{panel_prefix}_*"
    stack(
        output_root=output_root,
        out_csv=stack_path,
        panel_glob=panel_glob,
        min_length=9,
        max_length=max_length,
        q_value=0.01,
        pep=0.01,
        max_substitutions=MASS_EQUIV_MAX_SUBSTITUTIONS,
        chunk=1200,
    )


def submit_fdp_reports(
    config: DictConfig,
    dependencies: tuple[str, ...],
    output_root: Path,
    panel_prefix: str,
    max_length: int | None,
) -> str:
    """Submit the FDP report over every panel under ``output_root`` after ``dependencies``.

    Parameters
    ----------
    config : omegaconf.DictConfig
        Any panel's configuration, for executor and analysis-stage settings.
    dependencies : tuple[str, ...]
        SLURM job IDs that must succeed first.
    output_root : pathlib.Path
        Root holding the ``{panel_prefix}_*`` panels.
    panel_prefix : str
        Panel directory prefix.
    max_length : int | None
        Longest counted panel member; None counts every length.

    Returns
    -------
    str
        SLURM job ID of the report.
    """
    executor_options = OmegaConf.to_container(config.workflow.executor, resolve=True)
    executor_options["folder"] = str(output_root / f"{panel_prefix}_fdp_logs" / "%j")
    executor = submitit.AutoExecutor(**executor_options)
    parameters = OmegaConf.to_container(config.workflow.stages.analysis, resolve=True)
    parameters.update(name="entrapment-fdp-report", timeout_min=360, cpus_per_task=4, mem_gb=32)
    executor.update_parameters(**parameters)
    if dependencies:
        executor.update_parameters(slurm_dependency=f"afterok:{':'.join(dependencies)}")
    job = executor.submit(_run_fdp_reports, output_root, panel_prefix, max_length)
    job_id = str(job.job_id).split("_", maxsplit=1)[0]
    logger.info("Submitted final FDP reports as SLURM job {}.", job_id)
    return job_id


def _submit_workflows_and_reports(
    configs: list[tuple[Path, DictConfig]],
    output_root: Path,
    panel_prefix: str,
) -> Path:
    existing = [output_dir for output_dir, _ in configs if (output_dir / "dia_search_submission.json").exists()]
    if existing:
        raise FileExistsError(f"Submission manifests already exist: {', '.join(map(str, existing))}")

    submissions: list[dict[str, object]] = []
    analysis_job_ids: list[str] = []
    for output_dir, config in configs:
        job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
        submissions.append({"output_dir": str(output_dir), "job_ids": job_ids})
        analysis_job_ids.append(job_ids["analysis"])
    report_job_id = submit_fdp_reports(
        configs[0][1],
        tuple(analysis_job_ids),
        output_root,
        panel_prefix,
        max_length=None,
    )
    receipt_path = output_root / f"{panel_prefix}_submissions.json"
    payload = {
        "panel_prefix": panel_prefix,
        "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
        "workflows": submissions,
        "fdp_report_job_id": report_job_id,
        "result": str(_result_path(output_root, panel_prefix)),
    }
    receipt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote experiment submission receipt to {}.", receipt_path)
    return receipt_path


def _run_generation(  # noqa: PLR0913
    output_root: Path,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
    dataset: str,
    cpu_partition: str,
    panel_prefix: str,
    *,
    include_shuffled: bool,
) -> None:
    build_all_panels(
        output_root,
        proteome_dir,
        contaminant_fastas,
        panel_prefix,
        prediction_root=prediction_root,
        include_shuffled=include_shuffled,
    )
    validate_all(output_root, panel_prefix, include_shuffled=include_shuffled)
    configs = compose_workflow_configs(
        output_root,
        dataset,
        cpu_partition,
        panel_prefix,
        include_shuffled=include_shuffled,
    )
    _submit_workflows_and_reports(configs, output_root, panel_prefix)


@app.command()
def run(  # noqa: PLR0913
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT, help="Destination for entrapment outputs."),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT, help="Prediction input root."),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    dataset: str = typer.Option(DEFAULT_DATASET),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    include_shuffled: bool = typer.Option(  # noqa: FBT001
        default=DEFAULT_INCLUDE_SHUFFLED, help="Include each target's shuffled-entrapment control."
    ),
) -> None:
    """Build all panels, submit every search, and schedule the final FDP tables."""
    specs = output_specs(output_root, panel_prefix, include_shuffled=include_shuffled)
    existing_panels = [output_dir for _, _, output_dir in specs if output_dir.exists()]
    receipt_path = output_root / f"{panel_prefix}_submissions.json"
    launch_path = output_root / f"{panel_prefix}_launch.json"
    existing = [
        path
        for path in (*existing_panels, _result_path(output_root, panel_prefix), receipt_path, launch_path)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Generation already exists: {', '.join(map(str, existing))}")
    missing = [path for path in contaminant_fastas if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing contaminant FASTAs: {', '.join(map(str, missing))}")
    if not proteome_dir.is_dir():
        raise FileNotFoundError(f"Missing proteome directory: {proteome_dir}")

    configs: list[DictConfig] = []
    for target, entrap, output_dir in specs:
        if entrap != "shuffled":
            validate_foreign_panel_inputs(target, entrap, prediction_root, proteome_dir, contaminant_fastas)
        config = compose_workflow_config(target, output_dir, dataset, cpu_partition)
        validate_static_inputs(config, select_steps(config))
        configs.append(config)

    output_root.mkdir(parents=True, exist_ok=True)
    config = configs[0]
    executor_options = OmegaConf.to_container(config.workflow.executor, resolve=True)
    executor_options["folder"] = str(output_root / f"{panel_prefix}_coordinator_logs" / "%j")
    executor = submitit.AutoExecutor(**executor_options)
    parameters = OmegaConf.to_container(config.workflow.stages.analysis, resolve=True)
    parameters.update(
        name="entrapment-build-submit", timeout_min=1440, cpus_per_task=PANEL_BUILD_CPUS, mem_gb=PANEL_BUILD_MEM_GB
    )
    executor.update_parameters(**parameters)
    job = executor.submit(
        _run_generation,
        output_root,
        prediction_root,
        proteome_dir,
        tuple(contaminant_fastas),
        dataset,
        cpu_partition,
        panel_prefix,
        include_shuffled=include_shuffled,
    )
    job_id = str(job.job_id).split("_", maxsplit=1)[0]
    payload = {
        "status": "submitted",
        "coordinator_job_id": job_id,
        "panel_prefix": panel_prefix,
        "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
        "submission_receipt": str(receipt_path),
        "result": str(_result_path(output_root, panel_prefix)),
    }
    launch_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Submitted fire-and-forget coordinator as SLURM job {}; receipt: {}.", job_id, launch_path)


def _archive_submission_manifest(output_dir: Path) -> None:
    manifest_path = output_dir / "dia_search_submission.json"
    if not manifest_path.is_file():
        return
    history_path = output_dir / "dia_search_submission_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    history.append(
        {
            "archived_at": datetime.now(UTC).isoformat(),
            "submission": json.loads(manifest_path.read_text(encoding="utf-8")),
        }
    )
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


@app.command("resubmit-incomplete")
def resubmit_incomplete(
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    dataset: str = typer.Option(DEFAULT_DATASET),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    include_shuffled: bool = typer.Option(  # noqa: FBT001
        default=DEFAULT_INCLUDE_SHUFFLED, help="Include each target's shuffled-entrapment control."
    ),
) -> None:
    """Resubmit incomplete workflows from their earliest safe restart stage."""
    validate_all(output_root, panel_prefix, include_shuffled=include_shuffled)
    configs = compose_workflow_configs(
        output_root,
        dataset,
        cpu_partition,
        panel_prefix,
        include_shuffled=include_shuffled,
    )
    submissions: list[dict[str, object]] = []
    analysis_job_ids: list[str] = []
    for output_dir, config in configs:
        search_dirs = sorted(output_dir.glob("search_*_diann"))
        report_paths = [search_dir / "report.parquet" for search_dir in search_dirs]
        if (output_dir / "dia_search_report.txt").is_file() and any(path.is_file() for path in report_paths):
            continue
        if any(path.is_file() for path in report_paths):
            restart_stage = "analysis"
        elif (output_dir / "speclib.tsv").is_file():
            if search_dirs:
                raise FileExistsError(f"Incomplete DIA-NN search directory requires inspection: {search_dirs[0]}")
            restart_stage = "search"
        else:
            restart_stage = "speclib"
        config.workflow.from_stage = restart_stage
        _archive_submission_manifest(output_dir)
        job_ids = submit_dia_search_pipeline(config, REPOSITORY_ROOT)
        analysis_job_ids.append(job_ids["analysis"])
        submissions.append(
            {
                "output_dir": str(output_dir),
                "restart_stage": restart_stage,
                "job_ids": job_ids,
            }
        )
    report_job_id = submit_fdp_reports(
        configs[0][1],
        tuple(analysis_job_ids),
        output_root,
        panel_prefix,
        max_length=None,
    )
    receipt_path = output_root / f"{panel_prefix}_resubmissions.json"
    payload = {
        "workflows": submissions,
        "fdp_report_job_id": report_job_id,
        "result": str(_result_path(output_root, panel_prefix)),
    }
    receipt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Resubmitted {} incomplete workflows; receipt: {}.", len(submissions), receipt_path)


if __name__ == "__main__":
    app()
