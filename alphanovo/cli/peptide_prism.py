"""Command-line interface for reusable AlphaNovo Peptide-PRISM operations."""

from pathlib import Path

import typer
from loguru import logger

from alphanovo.peptide_prism.aggregation import aggregate, build_breakdown
from alphanovo.peptide_prism.conversion import (
    DEFAULT_PEPTIDE_COLUMN,
    CohortConversionOptions,
    PeaksConversionOptions,
    convert_cohort,
    convert_prediction_file,
)

app = typer.Typer(add_completion=False)


def _annotation_priority(value: str) -> tuple[str, ...]:
    annotations = tuple(annotation.strip() for annotation in value.split(",") if annotation.strip())
    if not annotations:
        raise typer.BadParameter("annotation priority must contain at least one name")
    return annotations


@app.command("convert-file")
def convert_file_command(  # noqa: PLR0913
    source: Path = typer.Option(..., "--source", exists=True, dir_okay=False),
    destination: Path = typer.Option(..., "--destination", dir_okay=False),
    low: float = typer.Option(..., "--low"),
    high: float = typer.Option(..., "--high"),
    min_length: int = typer.Option(..., "--min-length"),
    max_length: int = typer.Option(..., "--max-length"),
    peptide_column: str = typer.Option(DEFAULT_PEPTIDE_COLUMN, "--peptide-column"),
) -> None:
    """Convert one AlphaNovo prediction CSV using explicit calibration values."""
    input_rows, retained_rows = convert_prediction_file(
        source,
        destination,
        low=low,
        high=high,
        options=PeaksConversionOptions(
            min_length=min_length,
            max_length=max_length,
            peptide_column=peptide_column,
        ),
    )
    logger.info(
        "{}: {} input rows, {} retained at length {}-{} -> {}",
        source.name,
        input_rows,
        retained_rows,
        min_length,
        max_length,
        destination,
    )


@app.command("convert-cohort")
def convert_cohort_command(  # noqa: PLR0913
    predictions_dir: Path = typer.Option(..., "--predictions-dir", exists=True, file_okay=False),
    output_dir: Path = typer.Option(..., "--output-dir", file_okay=False),
    cohort: str = typer.Option(..., "--cohort"),
    min_length: int = typer.Option(..., "--min-length"),
    max_length: int = typer.Option(..., "--max-length"),
    p_low: float = typer.Option(..., "--p-low"),
    p_high: float = typer.Option(..., "--p-high"),
    peptide_column: str = typer.Option(DEFAULT_PEPTIDE_COLUMN, "--peptide-column"),
) -> None:
    """Convert one explicit cohort with a shared score calibration."""
    manifest, calibration = convert_cohort(
        predictions_dir=predictions_dir,
        output_dir=output_dir,
        options=CohortConversionOptions(
            cohort=cohort,
            p_low=p_low,
            p_high=p_high,
            peaks=PeaksConversionOptions(
                min_length=min_length,
                max_length=max_length,
                peptide_column=peptide_column,
            ),
        ),
    )
    logger.info(
        "{}: {} files, ALC anchors {:.3f}-{:.3f} -> {}",
        cohort,
        len(manifest),
        calibration["lo"],
        calibration["hi"],
        output_dir,
    )


@app.command("aggregate")
def aggregate_command(
    prism_output: Path = typer.Option(..., "--prism-output", exists=True, file_okay=False),
    output_tsv: Path = typer.Option(..., "--output-tsv", dir_okay=False),
    annotation_priority: str = typer.Option(..., "--annotation-priority"),
    q: float = typer.Option(..., "--q"),
    empirical_fdr: float | None = typer.Option(None, "--empirical-fdr"),
) -> None:
    """Aggregate one explicit Peptide-PRISM output directory."""
    counts = aggregate(
        prism_output,
        annotation_priority=_annotation_priority(annotation_priority),
        q=q,
        empirical_fdr=empirical_fdr,
    )
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_tsv, sep="\t", index=False)

    breakdown = build_breakdown(counts)
    logger.info("Wrote {} ({} annotations)", output_tsv, len(counts))
    logger.info(
        "total={:,} canonical(CDS)={:,} non-canonical={:,} variant={:,}",
        breakdown.total,
        breakdown.canonical,
        breakdown.non_canonical,
        breakdown.variant,
    )


if __name__ == "__main__":
    app()
