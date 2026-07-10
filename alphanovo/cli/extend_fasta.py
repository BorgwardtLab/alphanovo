"""Typer interface for extending a FASTA with peptide predictions."""

from pathlib import Path

import typer
from loguru import logger

from alphanovo.fasta.extension import FilterOptions, extend_fasta, log_filter_summary
from alphanovo.utils.logging import configure_logging

app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    predictions: list[str] = typer.Option(
        ...,
        help="Paths or glob patterns to predictions.csv files. Repeat for multiple files.",
    ),
    fasta: Path = typer.Option(..., help="Reference FASTA file to extend."),
    output_fasta: Path = typer.Option(..., help="Destination augmented FASTA file."),
    min_score: float = typer.Option(..., help="Minimum prediction score."),
    use_anchor_bags: bool = typer.Option(default=True, help="Use sequence_with_bags for partial FASTA matching."),  # noqa: FBT001
    require_full_coverage: bool = typer.Option(default=False, help="Reject predictions containing unresolved bags."),  # noqa: FBT001
    prefix: str = typer.Option("alphanovo", help="Synthetic FASTA identifier prefix."),
    mass_equiv: bool = typer.Option(default=True, help="Remove mass-equivalent reference matches."),  # noqa: FBT001
    remove_precursor_penalty: bool = typer.Option(default=False, help="Add one to negative scores before filtering."),  # noqa: FBT001
) -> None:
    """Filter predictions and append novel peptide sequences to a FASTA."""
    output_path = output_fasta.resolve()
    configure_logging(output_path.with_suffix(".extend_fasta.log"))
    options = FilterOptions(
        use_anchor_bags=use_anchor_bags,
        mass_equiv=mass_equiv,
        require_full_coverage=require_full_coverage,
        remove_precursor_penalty=remove_precursor_penalty,
    )
    try:
        result = extend_fasta(predictions, fasta.resolve(), output_path, min_score, options, prefix=prefix)
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    log_filter_summary(result, output_path)


if __name__ == "__main__":
    app()
