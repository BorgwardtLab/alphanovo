"""Validate and submit the enzyme-filtered JBMR entrapment workflows."""

import json
import math
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from alphanovo.cli.dia_search import (
    select_steps,
    submit_dia_search_pipeline,
    submitit_executor,
    validate_selected_steps,
    validate_static_inputs,
)
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.jbmr_entrapment.build import (
    DEFAULT_CONTAMINANT_FASTA,
    DEFAULT_JBMR_ROOT,
    DEFAULT_PROTEOME_DIR,
    ENZYME_RECORD_MARKERS,
    MASS_EQUIV_MAX_SUBSTITUTIONS,
    _filter_options,
    _universe_screen_receipt,
    build_foreign_panel,
    validate_foreign_panel_inputs,
)
from experiments.jbmr_entrapment.fdp_report import stack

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
DEFAULT_INCLUDE_SHUFFLED = False

app = typer.Typer(add_completion=False)


def _result_path(jbmr_root: Path, panel_prefix: str) -> Path:
    return jbmr_root / f"{panel_prefix}_fdp_stack.csv"


def output_specs(
    jbmr_root: Path,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[tuple[str, str, Path]]:
    """Return the foreign and shuffled output specifications.

    Parameters
    ----------
    jbmr_root : pathlib.Path
        Root of the JBMR experiment outputs.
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
        specs.append((target, entrap, jbmr_root / target / f"{panel_prefix}_{entrap}"))
        if include_shuffled:
            specs.append((target, "shuffled", jbmr_root / target / f"{panel_prefix}_shuffled"))
    return specs


def build_all_foreign_panels(
    jbmr_root: Path = DEFAULT_JBMR_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fasta: Path = DEFAULT_CONTAMINANT_FASTA,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
) -> list[Path]:
    """Build every foreign-entrapment panel in a fresh generation.

    Parameters
    ----------
    jbmr_root : pathlib.Path
        Root containing species predictions and experiment outputs.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fasta : pathlib.Path
        FASTA providing curated enzyme records for panel filtering.
    panel_prefix : str
        Directory prefix identifying this panel generation.
    Returns
    -------
    list[pathlib.Path]
        Newly built panel directories in submission order.
    """
    specs = output_specs(jbmr_root, panel_prefix, include_shuffled=False)
    existing = [output_dir for _, _, output_dir in specs if output_dir.exists()]
    if existing:
        raise FileExistsError(f"Panel generation already exists: {', '.join(map(str, existing))}")
    if not contaminant_fasta.is_file():
        raise FileNotFoundError(f"Missing contaminant FASTA: {contaminant_fasta}")
    if not proteome_dir.is_dir():
        raise FileNotFoundError(f"Missing proteome directory: {proteome_dir}")

    for target, entrap, _ in specs:
        validate_foreign_panel_inputs(target, entrap, jbmr_root, proteome_dir, contaminant_fasta)
    for target, entrap, output_dir in specs:
        build_foreign_panel(
            target,
            entrap,
            output_dir,
            jbmr_root,
            proteome_dir,
            contaminant_fasta,
        )
    paths = [output_dir for _, _, output_dir in specs]
    logger.info("Built {} depth-{} foreign-entrapment panels.", len(paths), MASS_EQUIV_MAX_SUBSTITUTIONS)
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


def validate_output(  # noqa: C901, PLR0912, PLR0915
    target: str, entrap: str, output_dir: Path
) -> dict[str, object]:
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
    if any(any(marker in header for marker in ENZYME_RECORD_MARKERS) for header in extended_records):
        raise ValueError(f"Filter-only enzyme record leaked into {extended_fasta}")
    return receipt


def validate_all(
    jbmr_root: Path = DEFAULT_JBMR_ROOT,
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[dict[str, object]]:
    """Validate the selected enzyme-filtered entrapment outputs.

    Parameters
    ----------
    jbmr_root : pathlib.Path
        Root of the JBMR experiment outputs.

    Returns
    -------
    list[dict[str, object]]
        Validated receipts in submission order.
    """
    receipts = [
        validate_output(target, entrap, path)
        for target, entrap, path in output_specs(jbmr_root, panel_prefix, include_shuffled=include_shuffled)
    ]
    logger.info("Validated {} entrapment outputs.", len(receipts))
    return receipts


DEFAULT_DATASET = "jbmr"


def _compose_workflow_config(
    target: str,
    output_dir: Path,
    dataset: str,
    gpu_partition: str,
    cpu_partition: str,
) -> DictConfig:
    config_dir = REPOSITORY_ROOT / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(
            config_name="dia_search",
            overrides=[
                f"dia_search/dataset={dataset}",
                f"jbmr.species={target}",
                f"paths.output_dir={output_dir}",
                "workflow.from_stage=speclib",
                f"workflow.hardware.gpu_partition={gpu_partition}",
                f"workflow.hardware.cpu_partition={cpu_partition}",
            ],
        )


def compose_workflow_configs(  # noqa: PLR0913
    jbmr_root: Path = DEFAULT_JBMR_ROOT,
    dataset: str = DEFAULT_DATASET,
    gpu_partition: str = "p.hpcl93",
    cpu_partition: str = "p.hpcl93",
    panel_prefix: str = DEFAULT_PANEL_PREFIX,
    *,
    include_shuffled: bool = DEFAULT_INCLUDE_SHUFFLED,
) -> list[tuple[Path, DictConfig]]:
    """Compose and preflight all DIA-NN workflow configurations.

    Parameters
    ----------
    jbmr_root : pathlib.Path
        Root of the JBMR experiment outputs.
    dataset : str
        JBMR panel dataset profile. Species metadata is composed separately.
    gpu_partition : str
        SLURM partition for the spectral-library stage.
    cpu_partition : str
        SLURM partition for the DIA-NN search and analysis stages.

    Returns
    -------
    list[tuple[pathlib.Path, omegaconf.DictConfig]]
        Output directories and resolved Hydra configurations.
    """
    configs: list[tuple[Path, DictConfig]] = []
    specs = output_specs(jbmr_root, panel_prefix, include_shuffled=include_shuffled)
    for target, _, output_dir in specs:
        config = _compose_workflow_config(target, output_dir, dataset, gpu_partition, cpu_partition)
        validate_selected_steps(config, select_steps(config))
        configs.append((output_dir, config))
    logger.info("Preflight passed for {} DIA-NN workflows.", len(configs))
    return configs


@app.command("validate")
def validate_command(  # noqa: PLR0913
    jbmr_root: Path = typer.Option(DEFAULT_JBMR_ROOT),
    dataset: str = typer.Option(DEFAULT_DATASET),
    gpu_partition: str = typer.Option("p.hpcl93"),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    include_shuffled: bool = typer.Option(  # noqa: FBT001
        default=DEFAULT_INCLUDE_SHUFFLED, help="Include each target's shuffled-entrapment control."
    ),
) -> None:
    """Validate receipts, FASTAs, and all DIA-NN preflight inputs."""
    validate_all(jbmr_root, panel_prefix, include_shuffled=include_shuffled)
    compose_workflow_configs(
        jbmr_root,
        dataset,
        gpu_partition,
        cpu_partition,
        panel_prefix,
        include_shuffled=include_shuffled,
    )


def _run_fdp_reports(jbmr_root: Path, panel_prefix: str) -> None:
    stack_path = _result_path(jbmr_root, panel_prefix)
    panel_glob = f"{panel_prefix}_*"
    stack(
        jbmr_root=jbmr_root,
        out_csv=stack_path,
        panel_glob=panel_glob,
        min_length=9,
        q_value=0.01,
        pep=0.01,
        ms1_corr=0.2,
        max_substitutions=MASS_EQUIV_MAX_SUBSTITUTIONS,
        chunk=1200,
    )


def _submit_fdp_reports(
    config: DictConfig,
    dependencies: tuple[str, ...],
    jbmr_root: Path,
    panel_prefix: str,
) -> str:
    launcher = OmegaConf.create(OmegaConf.to_container(config.workflow.stages.analysis.launcher, resolve=True))
    launcher.name = "jbmr-fdp-report"
    launcher.submitit_folder = str(jbmr_root / f"{panel_prefix}_fdp_logs" / "%j")
    launcher.timeout_min = 360
    launcher.cpus_per_task = 4
    launcher.mem_gb = 32
    executor = submitit_executor(launcher, dependencies)
    job = executor.submit(_run_fdp_reports, jbmr_root, panel_prefix)
    job_id = str(job.job_id).split("_", maxsplit=1)[0]
    logger.info("Submitted final FDP reports as SLURM job {}.", job_id)
    return job_id


def _submit_workflows_and_reports(
    configs: list[tuple[Path, DictConfig]],
    jbmr_root: Path,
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
    report_job_id = _submit_fdp_reports(
        configs[0][1],
        tuple(analysis_job_ids),
        jbmr_root,
        panel_prefix,
    )
    receipt_path = jbmr_root / f"{panel_prefix}_submissions.json"
    payload = {
        "panel_prefix": panel_prefix,
        "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
        "workflows": submissions,
        "fdp_report_job_id": report_job_id,
        "result": str(_result_path(jbmr_root, panel_prefix)),
    }
    receipt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote experiment submission receipt to {}.", receipt_path)
    return receipt_path


def _run_generation(  # noqa: PLR0913
    jbmr_root: Path,
    proteome_dir: Path,
    contaminant_fasta: Path,
    dataset: str,
    gpu_partition: str,
    cpu_partition: str,
    panel_prefix: str,
) -> None:
    build_all_foreign_panels(
        jbmr_root,
        proteome_dir,
        contaminant_fasta,
        panel_prefix,
    )
    validate_all(jbmr_root, panel_prefix, include_shuffled=False)
    configs = compose_workflow_configs(
        jbmr_root,
        dataset,
        gpu_partition,
        cpu_partition,
        panel_prefix,
        include_shuffled=False,
    )
    _submit_workflows_and_reports(configs, jbmr_root, panel_prefix)


@app.command()
def run(  # noqa: PLR0913
    jbmr_root: Path = typer.Option(DEFAULT_JBMR_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fasta: Path = typer.Option(DEFAULT_CONTAMINANT_FASTA),
    dataset: str = typer.Option(DEFAULT_DATASET),
    gpu_partition: str = typer.Option("p.hpcl93"),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
) -> None:
    """Build all panels, submit every search, and schedule the final FDP tables."""
    specs = output_specs(jbmr_root, panel_prefix, include_shuffled=False)
    existing_panels = [output_dir for _, _, output_dir in specs if output_dir.exists()]
    receipt_path = jbmr_root / f"{panel_prefix}_submissions.json"
    launch_path = jbmr_root / f"{panel_prefix}_launch.json"
    existing = [
        path
        for path in (*existing_panels, _result_path(jbmr_root, panel_prefix), receipt_path, launch_path)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(f"Generation already exists: {', '.join(map(str, existing))}")
    if not contaminant_fasta.is_file():
        raise FileNotFoundError(f"Missing contaminant FASTA: {contaminant_fasta}")
    if not proteome_dir.is_dir():
        raise FileNotFoundError(f"Missing proteome directory: {proteome_dir}")

    configs: list[DictConfig] = []
    for target, entrap, output_dir in specs:
        validate_foreign_panel_inputs(target, entrap, jbmr_root, proteome_dir, contaminant_fasta)
        config = _compose_workflow_config(target, output_dir, dataset, gpu_partition, cpu_partition)
        validate_static_inputs(config, select_steps(config))
        configs.append(config)

    config = configs[0]
    launcher = OmegaConf.create(OmegaConf.to_container(config.workflow.stages.analysis.launcher, resolve=True))
    launcher.name = "jbmr-build-submit"
    launcher.submitit_folder = str(jbmr_root / f"{panel_prefix}_coordinator_logs" / "%j")
    launcher.timeout_min = 1440
    launcher.cpus_per_task = 4
    launcher.mem_gb = 32
    executor = submitit_executor(launcher)
    job = executor.submit(
        _run_generation,
        jbmr_root,
        proteome_dir,
        contaminant_fasta,
        dataset,
        gpu_partition,
        cpu_partition,
        panel_prefix,
    )
    job_id = str(job.job_id).split("_", maxsplit=1)[0]
    payload = {
        "status": "submitted",
        "coordinator_job_id": job_id,
        "panel_prefix": panel_prefix,
        "mass_equiv_max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
        "submission_receipt": str(receipt_path),
        "result": str(_result_path(jbmr_root, panel_prefix)),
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
def resubmit_incomplete(  # noqa: PLR0913
    jbmr_root: Path = typer.Option(DEFAULT_JBMR_ROOT),
    dataset: str = typer.Option(DEFAULT_DATASET),
    gpu_partition: str = typer.Option("p.hpcl93"),
    cpu_partition: str = typer.Option("p.hpcl93"),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    include_shuffled: bool = typer.Option(  # noqa: FBT001
        default=DEFAULT_INCLUDE_SHUFFLED, help="Include each target's shuffled-entrapment control."
    ),
) -> None:
    """Resubmit incomplete workflows from their earliest safe restart stage."""
    validate_all(jbmr_root, panel_prefix, include_shuffled=include_shuffled)
    configs = compose_workflow_configs(
        jbmr_root,
        dataset,
        gpu_partition,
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
    report_job_id = _submit_fdp_reports(
        configs[0][1],
        tuple(analysis_job_ids),
        jbmr_root,
        panel_prefix,
    )
    receipt_path = jbmr_root / f"{panel_prefix}_resubmissions.json"
    payload = {
        "workflows": submissions,
        "fdp_report_job_id": report_job_id,
        "result": str(_result_path(jbmr_root, panel_prefix)),
    }
    receipt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Resubmitted {} incomplete workflows; receipt: {}.", len(submissions), receipt_path)


if __name__ == "__main__":
    app()
