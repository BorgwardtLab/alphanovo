"""Input-bound, discovery-only technical-reinjection orchestration."""

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.dda_search import FragPipeRuntime, fragpipe_command, fragpipe_environment
from alphanovo.cli.extend_fasta import FilterOptions, _load_filtered_peptides
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import cli
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_search_space as search_space
from experiments.metaproteomics_explorations.manuscript import MIN_LENGTH, MIN_RESOLVED, MIN_SCORE
from experiments.metaproteomics_explorations.pooled_comparison import _copy_verified
from experiments.metaproteomics_explorations.reinjection_provenance import (
    start_workspace,
    validate_frozen_producers,
    validate_screen_proof,
)
from experiments.metaproteomics_explorations.reinjection_runtime import validate_search_runtime
from experiments.metaproteomics_explorations.validation import require as _require
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False)
FOLDS = {"A": [1, 4, 7, 10], "B": [2, 5, 8, 11], "C": [3, 6, 9, 12]}
ACCEPTANCE = {
    "psm_fdr": 0.01,
    "ion_fdr": 0.01,
    "peptide_fdr": 0.01,
    "criterion": "membership in separately Philosopher-filtered PSM, ion and peptide reports",
    "peptide_join": "PSM.Peptide = peptide.Peptide (literal)",
    "ion_join": "PSM.(Peptide,Modified Peptide,Charge) = ion.(Peptide Sequence,Modified Sequence,Charge)",
    "require_supporting_accepted_psm": True,
    "protein_level_fdr": False,
    "decoy_prefix": dda.DECOY_PREFIX,
}
RETENTION = "retain normalized sequence only when every eligible discovery observation is complete_no_hit; any complete_hit, incomplete or invalid excludes; retain literal forms and ownership separately"
REPORT_OVERRIDES = {
    "phi-report.pep-level-summary": "true",
    "phi-report.print-decoys": "true",
    "percolator.keep-tsv-files": "true",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def identity(path: Path) -> dict:
    return dda._file_identity(path)


def validate(value: dict) -> None:
    dda._validate_file_identity(value, "reinjection input")


def validate_folds(runs: list[dict], folds: dict) -> None:
    by_run = {row["run"]: row["injection"] for row in runs}
    _require(
        len(runs) == 12 and len(by_run) == 12 and (set(by_run.values()) == set(range(1, 13))),
        "Require exactly twelve unique technical acquisitions numbered 1..12",
    )
    tested = []
    _require(set(folds) == set(FOLDS), "Require folds A, B, C")
    for fold, split in folds.items():
        discovery, heldout = split["discovery"], split["heldout"]
        if len(discovery) != 8 or len(set(discovery)) != 8 or len(heldout) != 4 or len(set(heldout)) != 4:
            raise ValueError(f"{fold}: require eight discovery and four held-out acquisitions")
        if set(discovery) & set(heldout) or set(discovery) | set(heldout) != set(by_run):
            raise ValueError(f"{fold}: fold leakage or foreign acquisition")
        if {by_run[run] for run in heldout} != set(FOLDS[fold]):
            raise ValueError(f"{fold}: incorrect numbered fold")
        tested.extend(heldout)
    _require(sorted(tested) == sorted(by_run), "Every acquisition must be tested exactly once")


def frozen(root: Path) -> dict:
    value = load(root / "preflight" / "COMPLETE.json")
    validate_folds(value["runs"], value["folds"])
    validate_frozen_producers(root, value)
    selection = value["settings"]["selection"]
    _require(
        {key: selection[key] for key in ("min_score", "min_length", "min_resolved")}
        == {"min_score": MIN_SCORE, "min_length": MIN_LENGTH, "min_resolved": MIN_RESOLVED},
        "Frozen numerical candidate eligibility changed",
    )
    workflow = {
        key: setting
        for line in dda.WORKFLOW_TEMPLATE.read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
        for key, setting in [line.split("=", 1)]
    }
    workflow.update(dda._workflow_overrides(dda.SEARCH_SPACES["uhgp90"], Path("DATABASE")))
    workflow.update(REPORT_OVERRIDES)
    _require(
        value["settings"]["acceptance"] == ACCEPTANCE
        and value["settings"]["retention"] == RETENTION
        and (value["settings"]["workflow"] == workflow),
        "Frozen scientific policy or numerical workflow changed",
    )
    return value


def complete(stage: Path, expected: dict) -> bool:
    marker = stage / "COMPLETE.json"
    if not marker.exists():
        return False
    value = load(marker)
    if value["binding"] != expected:
        raise ValueError(f"Refuse incompatible reuse: {marker}")
    for item in value["outputs"].values():
        validate(item)
    return True


def _freeze_fold_inputs(*, analysis: dict, cohort: list[str], provenance: dict, source_root: Path) -> tuple:
    selected = {}
    for run in cohort:
        match = re.search(r"_TechnicalReplicates_(\d+)(?:_|$)", run)
        if match:
            selected[run] = int(match[1])
    predictions = {
        Path(item["path"]).name.removesuffix("_predictions.csv"): item
        for item in provenance["validated_merge_manifest"]["prediction_csvs"]
    }
    # Discover physical records, then use their own declared run and input paths.
    completions = {}
    for path in (source_root / "verification" / "perrun" / "uhgp90").glob("*/COMPLETE.json"):
        item = load(path)["input_identity"]["source"]
        if item["run"] in selected:
            _require(item["run"] not in completions, "Duplicate acquisition source record")
            completions[item["run"]] = (path, item)
    runs = []
    for run, number in sorted(selected.items(), key=lambda pair: pair[1]):
        path, item = completions[run]
        if item["analysis"]["analysis_runs"] != analysis:
            raise ValueError(f"{run}: acquisition is not bound to source cohort")
        prediction = predictions[run]
        if item["files"]["prediction_csv"] != prediction:
            raise ValueError(f"{run}: prediction provenance conflict")
        mzml = item["files"]["mzml"]
        for value in (prediction, mzml):
            validate(value)
        if Path(mzml["path"]).stem != run:
            raise ValueError(f"{run}: physical acquisition identity mismatch")
        runs.append(
            {
                "run": run,
                "injection": number,
                "prediction": prediction,
                "mzml": mzml,
                "acquisition_provenance": identity(path),
            }
        )
    folds = {
        fold: {
            "discovery": [r["run"] for r in runs if r["injection"] not in numbers],
            "heldout": [r["run"] for r in runs if r["injection"] in numbers],
        }
        for fold, numbers in FOLDS.items()
    }
    validate_folds(runs, folds)
    return runs, folds


@app.command()
def preflight(
    *, root: Annotated[Path, typer.Option()], source_root: Annotated[Path, typer.Option()], resume: bool = False
) -> None:
    """Freeze exact acquisition inputs without reading historical outcomes."""
    root = root.resolve()
    stage = root / "preflight"
    provenance_path = source_root / "PROVENANCE.json"
    start_workspace(
        stage,
        root,
        {"source_provenance": identity(provenance_path), "producer": identity(Path(__file__))},
        resume=resume,
    )
    provenance = load(provenance_path)
    analysis = provenance["summary_outputs"]["analysis_runs"]
    validate(analysis)
    cohort = pd.read_csv(analysis["path"])["sample"].tolist()
    _require(
        len(cohort) == 48 and len(set(cohort)) == 48 and (set(cohort) == set(provenance["cohort"]["samples"])),
        "Source is not the frozen 48-run cohort",
    )
    runs, folds = _freeze_fold_inputs(analysis=analysis, cohort=cohort, provenance=provenance, source_root=source_root)
    reference_identity = provenance["validated_merge_manifest"]["reference_manifest"]
    validate(reference_identity)
    reference_manifest = load(Path(reference_identity["path"]))
    references = {name: identity(Path(path)) for name, path in reference_manifest["partitions"].items()}
    _require(
        set(references) == {"microbial", "human", "contaminant"},
        "Require UHGP-90, human and contaminant references",
    )
    basis = stage / "baseline.faa"
    with basis.open("xb") as target:
        for name in ("microbial", "human", "contaminant"):
            with Path(references[name]["path"]).open("rb") as source:
                shutil.copyfileobj(source, target, 8 * 1024 * 1024)
            target.write(b"\n")
    workflow = {
        key: value
        for line in dda.WORKFLOW_TEMPLATE.read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
        for key, value in [line.split("=", 1)]
    }
    workflow.update(dda._workflow_overrides(dda.SEARCH_SPACES["uhgp90"], Path("DATABASE")))
    workflow.update(REPORT_OVERRIDES)
    producers = [identity(Path(module.__file__)) for module in (cli, dda)]
    settings = {
        "selection": {
            "min_score": MIN_SCORE,
            "min_length": MIN_LENGTH,
            "min_resolved": MIN_RESOLVED,
            "api": "cli._analysis_eligible_predictions + extend_fasta._load_filtered_peptides",
            "beam_policy": "all saved rows; package eligibility has no beam_rank filter",
        },
        "acceptance": ACCEPTANCE,
        "retention": RETENTION,
        "workflow": workflow,
        "chemistry_policy": "Only enabled workflow modifications; package directional deamidation cannot admit chemistry absent from frozen settings",
        "screen_requirement": "full allowed composition with observation-specific precursor and fragment constraints; no bounded negatives",
    }
    payload = {
        "root": str(root),
        "source_root": str(source_root.resolve()),
        "source_provenance": identity(provenance_path),
        "analysis_runs": analysis,
        "runs": runs,
        "folds": folds,
        "references": references,
        "reference_manifest": reference_identity,
        "basis": identity(basis),
        "settings": settings,
        "orchestrator_at_freeze": identity(Path(__file__)),
        "producers": producers,
        "tools": {
            "fragpipe": identity(dda.FRAGPIPE_BIN),
            "philosopher": identity(dda.PHILOSOPHER_BIN),
            "workflow_template": identity(dda.WORKFLOW_TEMPLATE),
        },
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "command": sys.argv,
        },
    }
    record(stage / "folds.json", folds)
    record(stage / "settings.json", settings)
    record(stage / "COMPLETE.json", payload)
    logger.info("Frozen twelve inputs and three disjoint 8/4 folds in {}", stage)


def extract_observations(row: dict, fold: str, temporary: Path) -> pd.DataFrame:
    """Retain raw observation ownership while delegating eligibility to package APIs."""
    path = Path(row["prediction"]["path"])
    validate(row["prediction"])
    eligible = cli._analysis_eligible_predictions(path, MIN_LENGTH, MIN_RESOLVED)
    eligible.to_csv(temporary, index=False)
    allowed, _, _, _, _, _ = _load_filtered_peptides(
        temporary, FilterOptions(score_min=MIN_SCORE, use_anchor_bags=False, use_mass_equiv=False)
    )
    raw = pd.read_csv(path)
    raw["prediction_row"] = raw.index
    keys = sorted(cli.PREDICTION_REQUIRED_COLUMNS)
    # Membership, rather than a join expanding duplicates, retains each original row once.
    allowed_keys = pd.MultiIndex.from_frame(eligible[keys])
    frame = raw.loc[pd.MultiIndex.from_frame(raw[keys]).isin(allowed_keys)].copy()
    frame = frame.loc[frame["score"] >= MIN_SCORE].copy()
    frame["sequence"] = frame[cli.PREDICTION_PEPTIDE_COLUMN]
    frame["normalized_sequence"] = frame["sequence"].map(normalize_peptide_sequence)
    _require(
        set(frame["normalized_sequence"]) == set(allowed), "Observation extraction disagrees with package selection"
    )
    frame["modified_sequence"] = frame[cli.PREDICTION_MODIFIED_COLUMN]
    frame["resolved_positions"] = frame[cli.PREDICTION_BAG_COLUMN].map(cli._count_resolved_positions)
    frame["run"] = row["run"]
    frame["fold"] = fold
    frame["observation_id"] = [f"{fold}:{row['run']}:{index}" for index in frame["prediction_row"]]
    frame["candidate_id"] = frame["normalized_sequence"].map(lambda value: hashlib.sha256(value.encode()).hexdigest())
    frame["mzml_path"] = row["mzml"]["path"]
    frame["precursor_mz"] = frame["prec_mz"]
    frame["charge"] = frame["prec_charge"]
    temporary.unlink()
    return frame


@app.command()
def discover(
    *, root: Annotated[Path, typer.Option()], fold: Annotated[str, typer.Option()], resume: bool = False
) -> None:
    """Extract only the eight discovery prediction files for one fold."""
    inputs = frozen(root)
    binding = {
        "preflight": identity(root / "preflight" / "COMPLETE.json"),
        "fold": fold,
        "producer": identity(Path(__file__)),
    }
    stage = root / "discovery" / fold
    if complete(stage, binding):
        return
    start_workspace(stage, root, binding, resume=resume)
    discovery = set(inputs["folds"][fold]["discovery"])
    frames = [
        extract_observations(row, fold, stage / "eligible.csv") for row in inputs["runs"] if row["run"] in discovery
    ]
    observations = pd.concat(frames, ignore_index=True)
    _require(
        not set(observations["run"]) - discovery and (not observations["observation_id"].duplicated().any()),
        "Discovery observation leakage or duplicate ownership",
    )
    observations.to_parquet(stage / "observations.parquet", index=False)
    candidates = observations[["candidate_id", "sequence", "normalized_sequence"]].drop_duplicates()
    candidates.to_parquet(stage / "candidates.parquet", index=False)
    record(
        stage / "COMPLETE.json",
        {
            "binding": binding,
            "fold": fold,
            "discovery_runs": sorted(discovery),
            "observations": len(observations),
            "outputs": {name: identity(stage / f"{name}.parquet") for name in ("observations", "candidates")},
        },
    )


def retain_candidates(observations: pd.DataFrame, statuses: pd.DataFrame) -> pd.DataFrame:
    """Conservatively exclude every candidate with conflicting or incomplete evidence."""
    keys = ["observation_id", "fold", "run", "candidate_id"]
    _require(
        not statuses["observation_id"].duplicated().any() and (not observations["observation_id"].duplicated().any()),
        "Duplicate observation ownership",
    )
    joined = observations.merge(
        statuses[[*keys, "status"]], on=keys, how="outer", validate="one_to_one", indicator=True
    )
    _require(
        bool(joined["_merge"].eq("both").all()), "Screen does not cover exact discovery observations or mixes ownership"
    )
    _require(
        bool(joined["status"].isin(["complete_hit", "complete_no_hit", "incomplete", "invalid"]).all()),
        "Unknown screening completion state",
    )
    grouped = joined.groupby("candidate_id", sort=True)
    _require(
        not grouped["normalized_sequence"].nunique().ne(1).any(),
        "Candidate identity merges distinct scientific sequences",
    )
    candidates = grouped["normalized_sequence"].first().to_frame()
    candidates["status_set"] = grouped["status"].agg(lambda values: ",".join(sorted(set(values))))
    candidates["retained"] = candidates["status_set"].eq("complete_no_hit")
    candidates["observation_count"] = grouped.size()
    return candidates.reset_index()


def _retained_discovery(*, binding: dict, fold: str, inputs: dict, root: Path) -> pd.DataFrame:
    discovery_path = root / "discovery" / fold / "COMPLETE.json"
    discovery = load(discovery_path)
    screen_path = root / "screen" / fold / "COMPLETE.json"
    screen = load(screen_path)
    proof = validate_screen_proof(root)
    validate(screen["validation"])
    _require(screen["validation"] == proof, "Screen validation proof changed; database creation/reuse forbidden")
    binding["validation"] = proof
    _require(
        discovery["binding"]["preflight"] == binding["preflight"] and discovery["fold"] == fold,
        "Discovery belongs to another freeze or fold",
    )
    _require(
        set(discovery["discovery_runs"]) == set(inputs["folds"][fold]["discovery"]),
        "Discovery acquisition leakage",
    )
    _require(screen["preflight"] == binding["preflight"], "Screen settings do not belong to frozen experiment")
    _require(screen["discovery"] == identity(discovery_path), "Screen discovery binding changed")
    _require(screen["reference"] == inputs["basis"], "Screen reference binding changed")
    for item in [*discovery["outputs"].values(), *screen["outputs"].values()]:
        validate(item)
    observations = pd.read_parquet(discovery["outputs"]["observations"]["path"])
    statuses = pd.read_parquet(screen["outputs"]["observations"]["path"])
    _require(
        observations["fold"].eq(fold).all() and set(observations["run"]).issubset(inputs["folds"][fold]["discovery"]),
        "Screen observations contain held-out or foreign acquisition evidence",
    )
    retained = retain_candidates(observations, statuses)
    _require(
        not statuses["status"].eq("incomplete").any(),
        "Screen resources or coverage are incomplete; augmented database cannot publish",
    )
    binding["discovery"] = identity(discovery_path)
    binding["screen"] = identity(screen_path)
    return retained


@app.command()
def database(
    root: Annotated[Path, typer.Option()],
    fold: Annotated[str, typer.Option()],
    arm: Annotated[str, typer.Option()],
    *,
    resume: bool = False,
) -> None:
    """Freeze a baseline or fully screened discovery-augmented target/decoy database."""
    _require(fold in FOLDS and arm in {"standard", "augmented"}, "Unknown fold or arm")
    inputs = frozen(root)
    binding = {
        "preflight": identity(root / "preflight" / "COMPLETE.json"),
        "fold": fold,
        "arm": arm,
        "producer": identity(Path(__file__)),
    }
    retained = None
    if arm == "augmented":
        retained = _retained_discovery(binding=binding, fold=fold, inputs=inputs, root=root)
    stage = root / "databases" / fold / arm
    if (stage / "COMPLETE.json").exists() and arm == "standard":
        existing = load(stage / "COMPLETE.json")
        _require(
            not any(existing["binding"][key] != binding[key] for key in ("preflight", "fold", "arm")),
            "Existing baseline belongs to different frozen inputs",
        )
        search_space.validate_search_construction(existing, inputs["settings"])
        for item in existing["outputs"].values():
            validate(item)
        return
    if complete(stage, binding):
        search_space.validate_search_construction(load(stage / "COMPLETE.json"), inputs["settings"])
        return
    start_workspace(stage, root, binding, resume=resume)
    construction = None
    if retained is None:
        fasta = stage / "verification" / "fasta" / "uhgp90.faa"
        fasta.parent.mkdir(parents=True)
        _copy_verified(inputs["basis"], fasta)
        for item in inputs["tools"].values():
            validate(item)
        dda.add_decoys(space="uhgp90", output_root=stage)
        outputs = {"fasta": identity(fasta), "decoys": identity(dda._decoy_for(stage, "uhgp90"))}
    else:
        retained["sequence"] = retained["normalized_sequence"]
        selected = retained.loc[retained["retained"], "normalized_sequence"].tolist()
        retained["protein_id"] = ""
        retained.loc[retained["retained"], "protein_id"] = [
            f"a|alphanovo_{fold}_{n}|alphanovo_{fold}_{n}" for n in range(1, len(selected) + 1)
        ]
        outputs, construction = search_space.build_additions(root, stage, fold, retained)
    completed = {"binding": binding, "outputs": outputs}
    record(stage / "COMPLETE.json", completed)
    if construction is not None:
        search_space.publish_construction(root, completed, construction)


def _prepare_search_inputs(*, db: dict, fold: str, inputs: dict, runtime: dict, stage: Path) -> tuple:
    search_database = stage / "database/matched_target_decoy.faa"
    search_database_identity = peptide_inputs.link_search_database(db["outputs"]["decoys"], search_database)
    adapter = peptide_inputs.build_adapter(
        Path(runtime["java_home"]), Path(runtime["tools"]["msfragger"]["path"]), stage / "intact_adapter"
    )
    heldout = inputs["folds"][fold]["heldout"]
    mzml_dir = stage / "inputs"
    mzml_dir.mkdir()
    for row in inputs["runs"]:
        if row["run"] in heldout:
            _copy_verified(row["mzml"], mzml_dir / Path(row["mzml"]["path"]).name)
    manifest = stage / "heldout.fp-manifest"
    with manifest.open("x") as handle:
        for run in heldout:
            handle.write(f"{mzml_dir / (run + '.mzML')}\t{dda.EXPERIMENT_NAME}\t\tDDA\n")
    workflow = stage / "heldout.workflow"
    settings = dict(inputs["settings"]["workflow"])
    settings["database.db-path"] = str(search_database)
    workflow.write_text("\n".join(f"{key}={value}" for key, value in settings.items()) + "\n")
    for item in inputs["tools"].values():
        validate(item)
    return search_database_identity, adapter, heldout, manifest, workflow, settings


@app.command()
def search(
    root: Annotated[Path, typer.Option()],
    fold: Annotated[str, typer.Option()],
    arm: Annotated[str, typer.Option()],
    ram_gb: int = 160,
    *,
    resume: bool = False,
) -> None:
    """Independently rescore exactly four held-out acquisitions in one search."""
    inputs = frozen(root)
    runtime_identity = validate_search_runtime(root)
    runtime = load(Path(runtime_identity["path"]))
    database_path = root / "databases" / fold / arm / "COMPLETE.json"
    db = load(database_path)
    _require(
        db["binding"]["preflight"] == identity(root / "preflight" / "COMPLETE.json"),
        "Database preflight binding mismatch",
    )
    _require(db["binding"]["fold"] == fold and db["binding"]["arm"] == arm, "Database belongs to another fold or arm")
    _require(
        arm != "augmented" or db["binding"]["validation"] == validate_screen_proof(root),
        "Augmented database scientific proof changed",
    )
    for item in db["outputs"].values():
        validate(item)
    if arm == "augmented":
        search_space.validate_search_construction(db, inputs["settings"])
    _require(
        db["outputs"]["fasta"]["sha256"] == inputs["basis"]["sha256"],
        "AN- target component differs from the common reference",
    )
    stage = root / "searches" / fold / arm
    binding = {
        "preflight": identity(root / "preflight" / "COMPLETE.json"),
        "database": identity(database_path),
        "fold": fold,
        "arm": arm,
        "producer": identity(Path(__file__)),
        "runtime": runtime_identity,
        "intact_adapter_source": identity(peptide_inputs.ADAPTER_SOURCE),
    }
    if (stage / "COMPLETE.json").exists():
        existing = load(stage / "COMPLETE.json")
        _require(
            not any(
                existing["binding"][key] != binding[key] for key in ("preflight", "database", "fold", "arm", "runtime")
            )
            and existing["settings"] == inputs["settings"]
            and (existing["heldout_runs"] == inputs["folds"][fold]["heldout"]),
            "Completed search is not equivalent to the requested comparison",
        )
        search_space.validate_search_construction(db, inputs["settings"])
        for item in existing["outputs"].values():
            validate(item)
        if arm == "augmented" or "search_database" in existing["outputs"]:
            peptide_inputs.validate_index_proof_manifest(
                stage,
                existing["command"],
                stage / "fragger.params",
                existing["outputs"]["search_database"],
                int(inputs["settings"]["workflow"]["msfragger.misc.slice-db"]),
            )
        return
    start_workspace(stage, root, binding, resume=resume)
    search_database_identity, adapter, heldout, manifest, workflow, settings = _prepare_search_inputs(
        db=db, fold=fold, inputs=inputs, runtime=runtime, stage=stage
    )
    search_runtime = FragPipeRuntime(
        dda.FRAGPIPE_BIN, dda.FRAGPIPE_ROOT / "tools", Path(runtime["java_home"]), ram_gb, len(os.sched_getaffinity(0))
    )
    command = fragpipe_command(search_runtime, adapter, workflow, manifest, stage)
    environment = fragpipe_environment(search_runtime.java_home, stage)
    record(
        stage / "LAUNCH.json", {"binding": binding, "command": command, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    )
    subprocess.run(command, cwd=stage, env=environment, check=True)  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
    record(
        stage / "intact_index_proofs.json",
        {
            "adapter": identity(adapter),
            "proofs": peptide_inputs.collect_index_proofs(
                stage,
                adapter=identity(adapter),
                parameters=stage / "fragger.params",
                database=search_database_identity,
                parts=int(settings["msfragger.misc.slice-db"]),
            ),
        },
    )
    outputs = {name: identity(stage / dda.EXPERIMENT_NAME / f"{name}.tsv") for name in ("psm", "ion", "peptide")}
    outputs["filter_log"] = identity(stage / dda.EXPERIMENT_NAME / "filter.log")
    outputs["intact_index_proofs"] = identity(stage / "intact_index_proofs.json")
    outputs["search_database"] = search_database_identity
    reported_runs = set(
        pd.read_csv(outputs["psm"]["path"], sep="\t", usecols=["Spectrum"])["Spectrum"].str.rsplit(".", n=3).str[0]
    )
    _require(bool(reported_runs.issubset(heldout)), "Search report contains discovery or foreign acquisitions")
    score_paths = sorted(
        path
        for path in stage.rglob("*")
        if path.is_file() and (path.suffix in {".pin", ".pepXML"} or "percolator" in path.name.lower())
    )
    _require(bool(any(path.suffix == ".pin" for path in score_paths)), "Missing retained target/decoy PIN scores")
    record(stage / "raw_scores.json", {"files": [identity(path) for path in score_paths]})
    outputs["raw_scores"] = identity(stage / "raw_scores.json")
    validate(search_database_identity)
    validate(binding["intact_adapter_source"])
    record(
        stage / "COMPLETE.json",
        {
            "binding": binding,
            "fold": fold,
            "arm": arm,
            "heldout_runs": heldout,
            "inputs": binding["preflight"],
            "database": binding["database"],
            "runtime": runtime_identity,
            "settings": inputs["settings"],
            "workflow": identity(workflow),
            "manifest": identity(manifest),
            "outputs": outputs,
            "command": command,
        },
    )


@app.command()
def submit(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    root: Annotated[Path, typer.Option()],
    fold: Annotated[str, typer.Option()],
    arm: Annotated[str, typer.Option()],
    partition: str = "p.hpcl94c",
    cpus: int = 32,
    memory_gb: int = 200,
    hours: int = 24,
    *,
    resume: bool = False,
) -> None:
    """Submit one independently scored four-run batch after database completion."""
    frozen(root)
    runtime_identity = validate_search_runtime(root)
    runtime = load(Path(runtime_identity["path"]))
    marker = root / "databases" / fold / arm / "COMPLETE.json"
    validate(identity(marker))
    stage = root / "submissions" / fold / arm
    binding = {"database": identity(marker), "fold": fold, "arm": arm, "runtime": runtime_identity}
    start_workspace(stage, root, binding, resume=resume)
    repository = Path(__file__).resolve().parents[2]
    script = stage / "search.sbatch"
    command = [
        sys.executable,
        "-m",
        "experiments.metaproteomics_explorations.reinjection_crossfit",
        "search",
        "--root",
        str(root.resolve()),
        "--fold",
        fold,
        "--arm",
        arm,
        "--ram-gb",
        str(memory_gb - 40),
    ]
    if resume:
        command.append("--resume")
    script.write_text(
        "#!/bin/bash -l\nset -euo pipefail\n"
        f'export JAVA_HOME={shlex.quote(runtime["java_home"])}\nexport PATH="$JAVA_HOME/bin:$PATH"\n'
        f"cd {shlex.quote(str(repository))}\n" + shlex.join(command) + "\n"
    )
    submission = subprocess.run(  # noqa: S603 -- fixed executable and explicit argv; shell is disabled
        [  # noqa: S607 -- cluster SLURM tools resolve from PATH
            "sbatch",
            "--parsable",
            f"--partition={partition}",
            f"--cpus-per-task={cpus}",
            f"--mem={memory_gb}G",
            f"--time={hours}:00:00",
            f"--output={stage}/slurm-%j.log",
            str(script),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    record(
        stage / "SUBMITTED.json",
        {
            "binding": binding,
            "job_id": submission.stdout.strip(),
            "script": identity(script),
            "database": identity(marker),
            "status": "submitted_not_complete",
            "command": command,
        },
    )
    typer.echo(submission.stdout.strip())


if __name__ == "__main__":
    app()
