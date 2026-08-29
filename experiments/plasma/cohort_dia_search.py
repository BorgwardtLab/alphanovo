"""Submit the per-donor DIA searches a plasma cohort is made of.

The cohort the panels read is not one search over 36 runs. It is 18 independent searches, one per
donor, each against a FASTA extended with only that donor's own predictions and covering only that
donor's two acquisitions. That shape is the claim: a peptide confirmed in a donor is evidence about
that donor, and a pooled search cannot say which donor a confirmation belongs to. A cohort-wide
combined search sits beside the per-donor ones for the panels that count identifications rather
than attributing them.

The manifest is derived from the finalized cohort rather than rebuilt from path patterns: the DIA
raw file of each donor and preparation is a fact about the acquisition, not about the checkpoint,
so a rerun changes only which predictions were searched and where the outputs go.

The canonical control is not rebuilt. It searches the unextended reference proteome, so it depends
on the reference and the DIA runs and on nothing the model produced; the existing control is linked
in rather than recomputed.
"""

import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.cli.dia_search import submit_dia_search_pipeline
from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from experiments.plasma.fasta_match import DONOR_PATTERN
from experiments.plasma.plasma_config import DIA_COHORT_DIR, MIN_RESOLVED_RESIDUES, N_DONORS

app = typer.Typer(add_completion=False)

CANONICAL_COHORT = DIA_COHORT_DIR
MANIFEST_COLUMNS = ("donor", "prediction_csv", "neat_raw", "spec_raw", "output_dir", "min_score", "bag_representation")
PREPARATION_MANIFEST = "preparation.json"


def _predictions_by_donor(predictions_dir: Path) -> dict[str, Path]:
    """Return the prediction CSV of each donor named in a predictions directory."""
    found: dict[str, Path] = {}
    for path in sorted(predictions_dir.glob("*_predictions.csv")):
        match = DONOR_PATTERN.search(path.name)
        if match is None:
            raise ValueError(f"prediction file does not name a donor: {path}")
        if match.group(1) in found:
            raise ValueError(f"{match.group(1)} has more than one prediction file in {predictions_dir}")
        found[match.group(1)] = path
    if len(found) != N_DONORS:
        raise ValueError(f"{predictions_dir} holds {len(found)} donor prediction files, expected {N_DONORS}")
    return found


def _file_identity(path: Path) -> dict[str, int | str]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _resolved_residue_count(pattern: object) -> int:
    resolved = re.sub(r"\[[^\]]*\]", "", str(pattern)).upper()
    return sum(residue in STANDARD_AMINO_ACIDS for residue in resolved)


def _preparation_contract(predictions_dir: Path, predictions: dict[str, Path]) -> dict:
    return {
        "schema": 1,
        "source_directory": str(predictions_dir.resolve(strict=True)),
        "minimum_resolved_residues": MIN_RESOLVED_RESIDUES,
        "inputs": {donor: _file_identity(path) for donor, path in predictions.items()},
    }


def _reuse_prepared_predictions(prepared_dir: Path, contract: dict, donors: set[str]) -> bool:
    if not prepared_dir.exists():
        return False
    manifest_path = prepared_dir / PREPARATION_MANIFEST
    if not manifest_path.is_file():
        raise FileExistsError(f"{prepared_dir} exists without {PREPARATION_MANIFEST}")
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected in contract.items():
        if record.get(key) != expected:
            raise ValueError(f"{prepared_dir} was prepared for a different {key}")
    prepared = _predictions_by_donor(prepared_dir)
    if set(prepared) != donors:
        raise ValueError(f"{prepared_dir} does not contain the recorded donor set")
    logger.info("reusing prepared predictions in {}", prepared_dir)
    return True


@app.command()
def prepare(
    predictions_dir: Path = typer.Option(..., help="Directory of raw per-donor prediction CSVs."),
    prepared_dir: Path = typer.Option(..., help="New directory for nine-resolved-residue prediction CSVs."),
) -> None:
    """Publish prediction CSVs filtered to the experiment's resolved-residue minimum."""
    predictions = _predictions_by_donor(predictions_dir)
    contract = _preparation_contract(predictions_dir, predictions)
    if _reuse_prepared_predictions(prepared_dir, contract, set(predictions)):
        return

    prepared_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = prepared_dir.parent / f".{prepared_dir.name}.{os.getpid()}.tmp"
    if staging.exists():
        raise FileExistsError(f"temporary preparation directory already exists: {staging}")
    staging.mkdir()
    rows: dict[str, dict[str, int]] = {}
    try:
        for donor, source in predictions.items():
            frame = pd.read_csv(source)
            if "sequence_with_bags" not in frame.columns:
                raise ValueError(f"{source} lacks sequence_with_bags")
            keep = frame["sequence_with_bags"].map(_resolved_residue_count) >= MIN_RESOLVED_RESIDUES
            filtered = frame.loc[keep]
            filtered.to_csv(staging / source.name, index=False)
            rows[donor] = {"input": len(frame), "prepared": len(filtered)}
        (staging / PREPARATION_MANIFEST).write_text(
            json.dumps({**contract, "rows": rows}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(prepared_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    logger.info("prepared {} donor prediction files in {}", len(predictions), prepared_dir)


def _manifest_input_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    candidate = path if path.is_absolute() else manifest_path.parent / path
    return candidate.resolve(strict=True)


@app.command()
def manifest(
    predictions_dir: Path = typer.Option(..., help="Directory of per-donor prediction CSVs for this rerun."),
    cohort_root: Path = typer.Option(..., help="Destination cohort directory."),
    canonical_cohort: Path = typer.Option(CANONICAL_COHORT, help="Finalized cohort supplying the DIA raw paths."),
) -> None:
    """Write the rerun's cohort manifest with resolved input and output paths."""
    source_manifest = canonical_cohort / "cohort_manifest.tsv"
    source = pd.read_csv(source_manifest, sep="\t")
    missing = set(MANIFEST_COLUMNS) - set(source.columns)
    if missing:
        raise ValueError(f"{source_manifest} lacks columns {sorted(missing)}")
    predictions = _predictions_by_donor(predictions_dir)
    rows = []
    for row in source.itertuples(index=False):
        if row.donor not in predictions:
            raise ValueError(f"no prediction file for {row.donor} in {predictions_dir}")
        rows.append(
            {
                "donor": row.donor,
                "prediction_csv": str(predictions[row.donor].resolve(strict=True)),
                "neat_raw": str(_manifest_input_path(source_manifest, row.neat_raw)),
                "spec_raw": str(_manifest_input_path(source_manifest, row.spec_raw)),
                "output_dir": str((cohort_root / row.donor).resolve()),
                "min_score": row.min_score,
                "bag_representation": row.bag_representation,
            }
        )
    cohort_root.mkdir(parents=True, exist_ok=True)
    destination = cohort_root / "cohort_manifest.tsv"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(destination, sep="\t", index=False)
    logger.info("wrote {} rows to {}", len(rows), destination)


def _write_dia_files(donor_dir: Path, neat_raw: str, spec_raw: str) -> Path:
    """Write one donor's two-acquisition DIA file list and return its path."""
    donor_dir.mkdir(parents=True, exist_ok=True)
    path = donor_dir / "dia_files.csv"
    frame = pd.DataFrame(
        [("LabCohort_Neat", neat_raw), ("LabCohort_SPEC", spec_raw)],
        columns=["project", "file"],
    )
    frame.to_csv(path, index=False)
    return path


def _submission_contract(cohort_root: Path, table: pd.DataFrame, dataset: str, from_stage: str) -> dict:
    scores = {float(value) for value in table["min_score"]}
    if len(scores) != 1:
        raise ValueError(f"{cohort_root}/cohort_manifest.tsv mixes minimum scores {sorted(scores)}")
    prediction_dirs = {Path(value).resolve(strict=True).parent for value in table["prediction_csv"]}
    if len(prediction_dirs) != 1:
        raise ValueError("cohort manifest must consume one prepared prediction directory")
    prepared_dir = prediction_dirs.pop()
    preparation_path = prepared_dir / PREPARATION_MANIFEST
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    if preparation.get("minimum_resolved_residues") != MIN_RESOLVED_RESIDUES:
        raise ValueError(f"{prepared_dir} does not enforce {MIN_RESOLVED_RESIDUES} resolved residues")
    return {
        "schema": 2,
        "cohort_root": str(cohort_root.resolve()),
        "dataset": dataset,
        "from_stage": from_stage,
        "filter": {
            "min_score": scores.pop(),
            "mass_equiv": True,
            "require_full_coverage": False,
        },
        "prediction_preparation": {
            "directory": str(prepared_dir),
            "manifest": _file_identity(preparation_path),
        },
        "speclib": {"min_len": MIN_RESOLVED_RESIDUES},
    }


def _load_submission_record(path: Path, contract: dict, donors: set[str]) -> dict:
    if not path.is_file():
        return {**contract, "written_utc": "", "job_ids_by_donor": {}}
    record = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in contract.items():
        if record.get(key) != expected:
            raise ValueError(f"{path} was written for a different {key}: {record.get(key)!r} != {expected!r}")
    submitted = set(record.get("job_ids_by_donor", {}))
    if not submitted <= donors:
        raise ValueError(f"{path} records donors outside the cohort: {sorted(submitted - donors)}")
    return record


def _write_submission_record(path: Path, record: dict) -> None:
    """Atomically persist completed donor submissions."""
    record["written_utc"] = datetime.now(UTC).isoformat()
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@app.command()
def submit(
    cohort_root: Path = typer.Option(..., help="Cohort directory holding cohort_manifest.tsv."),
    dataset: str = typer.Option("lab_cohort_tryptic", help="dia_search dataset config to start from."),
    from_stage: str = typer.Option("extend_fasta", help="First stage to run for every donor."),
) -> None:
    """Submit one four-stage chain per donor, checkpointing each completed submission."""
    table = pd.read_csv(cohort_root / "cohort_manifest.tsv", sep="\t")
    if len(table) != N_DONORS:
        raise ValueError(f"{cohort_root}/cohort_manifest.tsv holds {len(table)} donors, expected {N_DONORS}")
    if not table["donor"].is_unique:
        raise ValueError(f"{cohort_root}/cohort_manifest.tsv lists a donor more than once")
    path = cohort_root / "batch_submission.json"
    contract = _submission_contract(cohort_root, table, dataset, from_stage)
    record = _load_submission_record(path, contract, set(table["donor"]))
    submissions = record["job_ids_by_donor"]
    for row in table.itertuples(index=False):
        if row.donor in submissions:
            logger.info("{}: reusing recorded submission", row.donor)
            continue
        donor_dir = Path(row.output_dir)
        dia_files = _write_dia_files(donor_dir, row.neat_raw, row.spec_raw)
        overrides = [
            f"dia_search/dataset={dataset}",
            f"workflow.from_stage={from_stage}",
            f"paths.predictions=[{row.prediction_csv}]",
            f"paths.output_dir={donor_dir}",
            f"paths.dia_files={dia_files}",
            f"filter.min_score={row.min_score}",
            "filter.mass_equiv=true",
            "filter.require_full_coverage=false",
            f"speclib.min_len={MIN_RESOLVED_RESIDUES}",
        ]
        with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
            config = compose(config_name="dia_search", overrides=overrides)
        logger.info("{}: submitting from {} into {}", row.donor, from_stage, donor_dir)
        submissions[row.donor] = submit_dia_search_pipeline(config, here())
        _write_submission_record(path, record)
    logger.info("recorded {} donor submissions in {}", len(submissions), path)


@app.command("link-control")
def link_control(
    cohort_root: Path = typer.Option(..., help="Cohort directory to link the control into."),
    canonical_cohort: Path = typer.Option(CANONICAL_COHORT, help="Finalized cohort holding canonical_control."),
) -> None:
    """Link the finalized cohort's canonical control, which no rerun can change.

    The control searches the unextended reference proteome over the same acquisitions, so it is a
    property of the reference and the runs. Recomputing it would spend a library build and 18
    searches to reproduce the same numbers.
    """
    source = canonical_cohort / "canonical_control"
    if not source.is_dir():
        raise FileNotFoundError(f"no canonical control at {source}")
    destination = cohort_root / "canonical_control"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to replace {destination}")
    destination.symlink_to(source)
    logger.info("linked {} -> {}", destination, source)


@app.command()
def status(cohort_root: Path = typer.Option(..., help="Cohort directory holding batch_submission.json.")) -> None:
    """Print each donor's stage job ids and which of its artifacts exist."""
    record = json.loads((cohort_root / "batch_submission.json").read_text())
    for donor, jobs in record["job_ids_by_donor"].items():
        donor_dir = cohort_root / donor
        artifacts = [
            name
            for name in ("extended.fasta", "speclib.tsv", "dia_search_report.txt", "peptide_confirmations.tsv")
            if (donor_dir / name).exists()
        ]
        searches = [path.name for path in donor_dir.glob("search_*_diann") if (path / "report.parquet").exists()]
        logger.info(
            "{}: jobs {} | artifacts {} | searches {}", donor, OmegaConf.to_yaml(jobs).strip(), artifacts, searches
        )


if __name__ == "__main__":
    app()
