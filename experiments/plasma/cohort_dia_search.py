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
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.cli.dia_search import submit_dia_search_pipeline

app = typer.Typer(add_completion=False)

CANONICAL_COHORT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout_per_run_mass_equiv"
)
MANIFEST_COLUMNS = ("donor", "prediction_csv", "neat_raw", "spec_raw", "output_dir", "min_score", "bag_representation")
DONOR_PATTERN = re.compile(r"_(Ind\d+)_")
N_DONORS = 18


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


@app.command()
def manifest(
    predictions_dir: Path = typer.Option(..., help="Directory of per-donor prediction CSVs for this rerun."),
    cohort_root: Path = typer.Option(..., help="Destination cohort directory."),
    canonical_cohort: Path = typer.Option(CANONICAL_COHORT, help="Finalized cohort supplying the DIA raw paths."),
) -> None:
    """Write the rerun's cohort manifest, keeping every acquisition path from the finalized cohort."""
    source = pd.read_csv(canonical_cohort / "cohort_manifest.tsv", sep="\t")
    missing = set(MANIFEST_COLUMNS) - set(source.columns)
    if missing:
        raise ValueError(f"{canonical_cohort}/cohort_manifest.tsv lacks columns {sorted(missing)}")
    predictions = _predictions_by_donor(predictions_dir)
    rows = []
    for row in source.itertuples(index=False):
        if row.donor not in predictions:
            raise ValueError(f"no prediction file for {row.donor} in {predictions_dir}")
        rows.append(
            {
                "donor": row.donor,
                "prediction_csv": str(predictions[row.donor]),
                "neat_raw": row.neat_raw,
                "spec_raw": row.spec_raw,
                "output_dir": str(cohort_root / row.donor),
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


@app.command()
def submit(
    cohort_root: Path = typer.Option(..., help="Cohort directory holding cohort_manifest.tsv."),
    dataset: str = typer.Option("lab_cohort_tryptic", help="dia_search dataset config to start from."),
    from_stage: str = typer.Option("extend_fasta", help="First stage to run for every donor."),
) -> None:
    """Submit one four-stage chain per donor and record the job ids beside the outputs.

    The filter is pinned to the finalized cohort's definition rather than the dataset default:
    score 0.9, mass equivalence on, and no full-coverage requirement, because requiring a
    bag-free prediction would drop a quarter of the calls and change which population the
    panels describe.
    """
    table = pd.read_csv(cohort_root / "cohort_manifest.tsv", sep="\t")
    if len(table) != N_DONORS:
        raise ValueError(f"{cohort_root}/cohort_manifest.tsv holds {len(table)} donors, expected {N_DONORS}")
    submissions: dict[str, dict[str, str]] = {}
    for row in table.itertuples(index=False):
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
        ]
        with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
            config = compose(config_name="dia_search", overrides=overrides)
        logger.info("{}: submitting from {} into {}", row.donor, from_stage, donor_dir)
        submissions[row.donor] = submit_dia_search_pipeline(config, here())
    record = {
        "written_utc": datetime.now(UTC).isoformat(),
        "cohort_root": str(cohort_root),
        "dataset": dataset,
        "from_stage": from_stage,
        "filter": {"min_score": float(table["min_score"].iloc[0]), "mass_equiv": True, "require_full_coverage": False},
        "job_ids_by_donor": submissions,
    }
    path = cohort_root / "batch_submission.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    logger.info("wrote {}", path)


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
