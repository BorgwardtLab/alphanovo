"""Run a fresh pooled UHGP-90 comparison without modifying earlier search generations."""

import csv
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE, passes_percolator_probability
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations.cli import _frozen_file_identities
from experiments.metaproteomics_explorations.manuscript import MIN_LENGTH, MIN_RESOLVED, MIN_SCORE

app = typer.Typer(add_completion=False)
_SCREEN_PEPTIDES: list[str] = []


def _record(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _stage(root: Path, name: str) -> Path:
    destination = root / name
    destination.mkdir()
    configure_logging(destination / "stage.log")
    logger.info("Starting {} in exclusively reserved {}", name, destination)
    return destination


def _copy_verified(identity: dict, destination: Path) -> None:
    digest = hashlib.sha256()
    with Path(identity["path"]).open("rb") as source, destination.open("xb") as target:
        while block := source.read(8 * 1024 * 1024):
            target.write(block)
            digest.update(block)
    if digest.hexdigest() != identity["sha256"] or destination.stat().st_size != identity["size"]:
        raise ValueError(f"Input changed while copying {identity['path']}")


@app.command()
def preflight(root: Path) -> None:
    """Validate the frozen cohort and prepare a shared, immutable catalogue basis.

    Parameters
    ----------
    root : Path
        Exclusively reserved generation directory containing LAUNCH.json and SOURCE.json.
    """
    stage = _stage(root, "preflight")
    launch = _load(root / "LAUNCH.json")
    source = Path(launch["source_root"])
    logger.info("Validating frozen upstream provenance on the compute node")
    analysis = dda.validated_analysis_identity(source, require_current_producer=False)
    runs = dda._analysed_runs(source, analysis_identity=analysis)
    frozen = _load(source / "PROVENANCE.json")
    recorded_predictions = {
        Path(record["path"]).resolve(): record
        for record in _frozen_file_identities(frozen)
        if str(record["path"]).endswith("_predictions.csv")
    }
    predictions = []
    mzml = []
    for run in runs:
        prediction = (Path(launch["predictions_dir"]) / f"{run}_predictions.csv").resolve()
        if prediction not in recorded_predictions:
            raise ValueError(f"Prediction is not bound in the frozen analysis: {prediction}")
        predictions.append(recorded_predictions[prediction])
        logger.info("Binding mzML for {}", run)
        mzml.append(dda._file_identity(Path(launch["mzml_dir"]) / f"{run}.mzML"))
    (stage / "reference").symlink_to(source / "reference", target_is_directory=True)
    dda.build_reference(basis="uhgp90", output_root=stage)
    basis = dda._file_identity(stage / "verification" / "reference_uhgp90.faa")
    _record(
        stage / "COMPLETE.json",
        {
            "analysis": analysis,
            "runs": runs,
            "predictions": predictions,
            "mzml": mzml,
            "basis": basis,
            "workflow_template": dda._file_identity(dda.WORKFLOW_TEMPLATE),
            "fragpipe": dda._file_identity(dda.FRAGPIPE_BIN),
            "philosopher": dda._file_identity(dda.PHILOSOPHER_BIN),
            "source_snapshot": dda._file_identity(root / "SOURCE.json"),
            "filters": dda._expected_filters(dda.SEARCH_SPACES["uhgp90"]),
        },
    )
    logger.info("Prepared {} runs and one common catalogue basis", len(runs))


@app.command()
def build(root: Path) -> None:
    """Build the new pooled extended FASTA without collapsing overlapping predictions.

    Parameters
    ----------
    root : Path
        Generation directory with a completed preflight.
    """
    stage = _stage(root, "generation")
    inputs = _load(root / "preflight" / "COMPLETE.json")
    for identity in [inputs["basis"], *inputs["predictions"]]:
        dda._validate_file_identity(identity, "FASTA input")
    result = dda._extend_analysis_predictions(
        [Path(identity["path"]) for identity in inputs["predictions"]],
        Path(inputs["basis"]["path"]),
        stage / "uhgp90.faa",
        dda._AnalysisFilters(MIN_SCORE, MIN_LENGTH, MIN_RESOLVED, mass_equiv=True),
    )
    _record(
        stage / "COMPLETE.json",
        {
            "fasta": dda._file_identity(stage / "uhgp90.faa"),
            "statistics": vars(result.stats),
            "inputs": dda._file_identity(root / "preflight" / "COMPLETE.json"),
        },
    )
    logger.info("Extended FASTA contains {} appended peptides before the depth-two screen", result.stats.appended)


def _pin_screen_worker(cpu_queue: Queue, directory: Path) -> None:
    cpu = cpu_queue.get()
    os.sched_setaffinity(0, {cpu})
    logger.remove()
    logger.add(directory / f"worker_{cpu}.log")
    logger.info("Worker pinned to logical CPU {}", cpu)


def _screen_shard(shard: int, shards: int, background: Path, directory: Path) -> dict:
    table = dda._screen_peptides(_SCREEN_PEPTIDES[shard::shards], background)
    with (directory / f"shard_{shard}.parquet").open("xb") as handle:
        table.to_parquet(handle, index=False)
    return {"shard": shard, "peptides": len(table), "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


@app.command()
def screen(root: Path, shards: int = 256, worker_memory_gb: int = 24) -> None:
    """Screen candidates with one CPU-bound worker per allocated logical CPU.

    Parameters
    ----------
    root : Path
        Generation directory with a completed unscreened FASTA.
    shards : int
        Number of bounded peptide subsets, scheduled across the worker pool.
    worker_memory_gb : int
        Memory reservation per worker, checked against the SLURM allocation.
    """
    if shards < 1 or worker_memory_gb < 1:
        raise ValueError("shards and worker-memory-gb must be positive")
    stage = _stage(root, "screen")
    generated = _load(root / "generation" / "COMPLETE.json")
    inputs = _load(root / "preflight" / "COMPLETE.json")
    dda._validate_file_identity(generated["fasta"], "unscreened FASTA")
    dda._validate_file_identity(inputs["basis"], "screen basis")
    # Forked workers share this read-only peptide list instead of serializing it per shard.
    _SCREEN_PEPTIDES.clear()
    _SCREEN_PEPTIDES.extend(dda._appended_peptides(Path(generated["fasta"]["path"])))
    background = Path(inputs["basis"]["path"])
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) > shards:
        raise ValueError("Use at least as many shards as allocated logical CPUs")
    allocated_mb = int(os.environ["SLURM_MEM_PER_NODE"])
    if (len(cpus) * worker_memory_gb + 8) * 1024 > allocated_mb:
        raise ValueError(f"Insufficient memory for {len(cpus)} workers at {worker_memory_gb} GiB each")
    siblings = {
        str(cpu): Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        for cpu in cpus
    }
    logger.info("Using all {} allocated logical CPUs; SMT sibling map: {}", len(cpus), siblings)
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    for cpu in cpus:
        queue.put(cpu)
    measurements = []
    with ProcessPoolExecutor(
        max_workers=len(cpus), mp_context=context, initializer=_pin_screen_worker, initargs=(queue, stage)
    ) as pool:
        pending = {pool.submit(_screen_shard, shard, shards, background, stage) for shard in range(shards)}
        while pending:
            done, pending = wait(pending, timeout=60)
            measurements.extend(future.result() for future in done)
            logger.info("Depth-two screen: {}/{} shards complete", len(measurements), shards)
    table = pd.concat([pd.read_parquet(stage / f"shard_{shard}.parquet") for shard in range(shards)], ignore_index=True)
    if sorted(table["peptide"]) != sorted(_SCREEN_PEPTIDES):
        raise ValueError("Screen does not cover exactly the new appended peptide set")
    if bool((table["depth"] < 2).any()):
        raise ValueError("A depth-zero/one match survived the package FASTA filter")
    with (stage / "depth2.parquet").open("xb") as handle:
        table.to_parquet(handle, index=False)
    _record(
        stage / "COMPLETE.json",
        {
            "screen": dda._file_identity(stage / "depth2.parquet"),
            "generation": dda._file_identity(root / "generation" / "COMPLETE.json"),
            "basis": inputs["basis"],
            "logical_cpus": cpus,
            "smt_siblings": siblings,
            "worker_memory_gb": worker_memory_gb,
            "measurements": sorted(measurements, key=lambda value: value["shard"]),
        },
    )


@app.command()
def search(root: Path, augmented: Annotated[bool, typer.Option()], ram_gb: int = 160) -> None:
    """Search the pooled cohort against the extended FASTA or catalogue alone.

    Parameters
    ----------
    root : Path
        Generation directory with completed input preparation.
    augmented : bool
        Include independently filtered AlphaNovo predictions and the depth-two screen.
    ram_gb : int
        FragPipe memory limit, below the job's total memory allocation.
    """
    side = "augmented" if augmented else "standard"
    stage = _stage(root, side)
    inputs = _load(root / "preflight" / "COMPLETE.json")
    for key in ("workflow_template", "fragpipe", "philosopher", "basis", "source_snapshot"):
        dda._validate_file_identity(inputs[key], key)
    fasta_dir = stage / "verification" / "fasta"
    fasta_dir.mkdir(parents=True)
    fasta = fasta_dir / "uhgp90.faa"
    screen_identity = None
    if augmented:
        generated = _load(root / "generation" / "COMPLETE.json")
        screened = _load(root / "screen" / "COMPLETE.json")
        dda._validate_file_identity(screened["generation"], "screen generation")
        dda._validate_file_identity(screened["screen"], "screen table")
        _copy_verified(generated["fasta"], fasta)
        screen_identity = screened["screen"]
        dda._apply_depth2_screen(fasta, pd.read_parquet(screen_identity["path"]), Path(inputs["basis"]["path"]))
    else:
        _copy_verified(inputs["basis"], fasta)
    logger.info("Generating target/decoy database for {}", side)
    dda.add_decoys(space="uhgp90", output_root=stage)
    run_dir = stage / "verification" / "search" / "uhgp90"
    run_dir.mkdir(parents=True)
    mzml_dir = run_dir / "inputs"
    mzml_dir.mkdir()
    for identity in inputs["mzml"]:
        logger.info("Copying private search input {}", Path(identity["path"]).name)
        _copy_verified(identity, mzml_dir / Path(identity["path"]).name)
    manifest = run_dir / "uhgp90.fp-manifest"
    with manifest.open("x", encoding="utf-8") as handle:
        for run in inputs["runs"]:
            handle.write(f"{mzml_dir / (run + '.mzML')}\t{dda.EXPERIMENT_NAME}\t\tDDA\n")
    workflow = run_dir / "uhgp90.workflow"
    decoys = dda._decoy_for(stage, "uhgp90")
    dda._write_workflow(dda.SEARCH_SPACES["uhgp90"], decoys, workflow)
    home = run_dir / "fragpipe_home"
    home.mkdir()
    temporary = run_dir / "tmp"
    temporary.mkdir()
    environment = os.environ.copy()
    environment["JAVA_OPTS"] = f"{environment.get('JAVA_OPTS', '')} -Duser.home={home}"
    environment["TMPDIR"] = str(temporary)
    threads = len(os.sched_getaffinity(0))
    command = [
        str(dda.FRAGPIPE_BIN),
        "--headless",
        "--config-python",
        sys.executable,
        "--workflow",
        str(workflow),
        "--manifest",
        str(manifest),
        "--workdir",
        str(run_dir),
        "--config-tools-folder",
        str(dda.FRAGPIPE_ROOT / "tools"),
        "--ram",
        str(ram_gb),
        "--threads",
        str(threads),
    ]
    logger.info("Running {} pooled search: {}", side, command)
    subprocess.run(command, cwd=run_dir, env=environment, check=True)  # noqa: S603
    psm = run_dir / dda.EXPERIMENT_NAME / "psm.tsv"
    filter_log = run_dir / dda.EXPERIMENT_NAME / "filter.log"
    counts = dda._psm_counts(psm)
    diagnostic = dda._filter_log_counts(filter_log)
    _record(
        stage / "COMPLETE.json",
        {
            "augmented": augmented,
            "inputs": dda._file_identity(root / "preflight" / "COMPLETE.json"),
            "screen": screen_identity,
            "search_fasta": dda._file_identity(fasta),
            "target_decoy_fasta": dda._file_identity(decoys),
            "workflow": dda._file_identity(workflow),
            "manifest": dda._file_identity(manifest),
            "psm": dda._file_identity(psm),
            "filter_log": dda._file_identity(filter_log),
            "counts": counts,
            "filter_diagnostic": diagnostic,
            "command": command,
        },
    )
    logger.info("Completed {} pooled search: {}", side, counts)


def _population(psm: Path, runs: set[str]) -> tuple[set[str], set[str], set[str], int]:
    spectra: set[str] = set()
    peptides: set[str] = set()
    appended: set[str] = set()
    count = 0
    columns = ["Spectrum", "Peptide", "Protein", "Mapped Proteins", "Probability"]
    for chunk in pd.read_csv(
        psm,
        sep="\t",
        usecols=columns,
        dtype=str,
        keep_default_na=False,
        chunksize=100_000,
    ):
        for spectrum, peptide, protein, mapped, probability in chunk[columns].itertuples(index=False, name=None):
            if protein.startswith(dda.DECOY_PREFIX) or not passes_percolator_probability(probability):
                continue
            if not protein:
                raise ValueError("Qualifying PSM has no assigned protein")
            run, first, last, charge = spectrum.rsplit(".", 3)
            if run not in runs or not first.isdigit() or first != last or not charge.isdigit():
                raise ValueError(f"Unexpected spectrum identity {spectrum!r}")
            normalized = normalize_peptide_sequence(peptide)
            spectra.add(f"{run}.{int(first)}")
            peptides.add(normalized)
            if dda.PREDICTION_TAG in protein or dda.PREDICTION_TAG in mapped:
                appended.add(normalized)
            count += 1
    return spectra, peptides, appended, count


def _content_identity(identity: dict) -> tuple[str, int]:
    """Compare bytes independently of the generation's path and timestamp."""
    return identity["sha256"], identity["size"]


def _validated_mzml_inputs(inputs: dict) -> dict[str, tuple[str, int]]:
    runs = inputs["runs"]
    if not runs or len(runs) != len(set(runs)) or any(not run or Path(run).name != run for run in runs):
        raise ValueError("Search preflight has an invalid run cohort")
    mzml = {}
    for identity in inputs["mzml"]:
        path = Path(identity["path"])
        if path.suffix != ".mzML" or path.stem in mzml:
            raise ValueError("Search preflight has ambiguous mzML identities")
        dda._validate_file_identity(identity, "search preflight mzML")
        mzml[path.stem] = _content_identity(identity)
    if set(mzml) != set(runs):
        raise ValueError("Search preflight mzML identities do not match its run cohort")
    return mzml


def _validated_manifest(path: Path, mzml: dict[str, tuple[str, int]]) -> dict[str, list[str]]:
    manifest = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 4:
                raise ValueError("Invalid pooled search manifest row")
            mzml_path = Path(row[0])
            run = mzml_path.stem
            if mzml_path.suffix != ".mzML" or run not in mzml or run in manifest:
                raise ValueError("Pooled search manifest does not match its run cohort")
            if _content_identity(dda._file_identity(mzml_path)) != mzml[run]:
                raise ValueError(f"Pooled search mzML differs from its preflight: {run}")
            manifest[run] = row[1:]
    if set(manifest) != set(mzml):
        raise ValueError("Pooled search manifest does not cover its run cohort")
    return manifest


def _comparison_inputs(completion: dict, root: Path, *, augmented: bool) -> dict:
    """Validate a search's own provenance and return its searchable input signature."""
    if completion["augmented"] is not augmented:
        raise ValueError("Search completion has the wrong augmentation arm")
    dda._validate_file_identity(completion["inputs"], "search preflight")
    if Path(completion["inputs"]["path"]).resolve() != (root / "preflight" / "COMPLETE.json").resolve():
        raise ValueError("Search preflight belongs to a different generation")
    inputs = _load(Path(completion["inputs"]["path"]))
    runs = inputs["runs"]
    for key in ("basis", "workflow_template", "fragpipe", "philosopher", "source_snapshot"):
        dda._validate_file_identity(inputs[key], f"search preflight {key}")
    mzml = _validated_mzml_inputs(inputs)
    for key in ("search_fasta", "target_decoy_fasta", "workflow", "manifest", "psm", "filter_log"):
        dda._validate_file_identity(completion[key], f"pooled {key}")
    if completion["screen"] is not None:
        dda._validate_file_identity(completion["screen"], "pooled screen")
    if not augmented and _content_identity(completion["search_fasta"]) != _content_identity(inputs["basis"]):
        raise ValueError("Catalogue-only search FASTA differs from its basis")
    manifest = _validated_manifest(Path(completion["manifest"]["path"]), mzml)
    command = completion["command"]
    if Path(command[0]).resolve() != Path(inputs["fragpipe"]["path"]).resolve():
        raise ValueError("Search command does not use its bound FragPipe")
    if command.count("--config-tools-folder") != 1:
        raise ValueError("Search command has no unambiguous tools installation")
    tools_folder = Path(command[command.index("--config-tools-folder") + 1]).resolve()
    if not tools_folder.is_dir():
        raise ValueError(f"Search tools installation is missing: {tools_folder}")
    return {
        "runs": sorted(runs),
        "basis": _content_identity(inputs["basis"]),
        "mzml": mzml,
        "tools": {key: _content_identity(inputs[key]) for key in ("workflow_template", "fragpipe", "philosopher")},
        "tools_folder": str(tools_folder),
        "manifest": manifest,
        "workflow": [
            line
            for line in Path(completion["workflow"]["path"]).read_text().splitlines()
            if not line.startswith("database.db-path=")
        ],
    }


@app.command()
def compare(root: Path, standard_root: Annotated[Path | None, typer.Option("--standard-root")] = None) -> None:
    """Compare accepted spectra and distinct peptides from the two pooled searches.

    Parameters
    ----------
    root : Path
        Generation directory with the completed augmented pooled search.
    standard_root : Path, optional
        Generation supplying an equivalent catalogue-only search; defaults to root.
    """
    roots = {"standard": standard_root if standard_root is not None else root, "augmented": root}
    search_identities = {side: dda._file_identity(path / side / "COMPLETE.json") for side, path in roots.items()}
    completions = {side: _load(Path(identity["path"])) for side, identity in search_identities.items()}
    signatures = {
        side: _comparison_inputs(completion, roots[side], augmented=side == "augmented")
        for side, completion in completions.items()
    }
    for key in signatures["standard"]:
        if signatures["standard"][key] != signatures["augmented"][key]:
            raise ValueError(f"Searches differ in scientific inputs/settings: {key}")
    runs = set(signatures["augmented"]["runs"])
    populations = {side: _population(Path(completion["psm"]["path"]), runs) for side, completion in completions.items()}
    stage = _stage(root, "comparison")
    standard_spectra, standard_peptides, standard_appended, standard_psms = populations["standard"]
    augmented_spectra, augmented_peptides, augmented_appended, augmented_psms = populations["augmented"]
    if standard_appended:
        raise ValueError("Catalogue-only search contains AlphaNovo assignments")
    with (stage / "peptide_membership.tsv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["peptide_il_normalized", "standard", "augmented", "appended_assignment"])
        writer.writerows(
            (peptide, peptide in standard_peptides, peptide in augmented_peptides, peptide in augmented_appended)
            for peptide in sorted(standard_peptides | augmented_peptides)
        )
    counts: dict[str, int | dict[str, int]] = {
        "run_count": len(runs),
        "standard_psms": standard_psms,
        "augmented_psms": augmented_psms,
    }
    for unit, before, after in (
        ("spectra", standard_spectra, augmented_spectra),
        ("distinct_peptides", standard_peptides, augmented_peptides),
    ):
        counts[unit] = {
            "standard": len(before),
            "augmented": len(after),
            "shared": len(before & after),
            "standard_only": len(before - after),
            "augmented_only": len(after - before),
        }
    _record(
        stage / "COMPLETE.json",
        {
            "counts": counts,
            "acceptance": REPORTED_PSM_ACCEPTANCE,
            "probability_filter": dda._file_identity(Path(passes_percolator_probability.__code__.co_filename)),
            "peptide_membership": dda._file_identity(stage / "peptide_membership.tsv"),
            "searches": search_identities,
            "equivalent_search_inputs": signatures["augmented"],
            "tool_identity_limitations": [
                "The original generation did not independently hash the MSFragger/JAR inventory; "
                "equivalence requires the same recorded tools installation, bound FragPipe/Philosopher/template "
                "identities and generated workflow."
            ],
            "interpretation": "Two independently filtered pooled searches; appended assignment does not establish biological novelty.",
        },
    )
    logger.info("Paired pooled comparison: {}", counts)


if __name__ == "__main__":
    app()
