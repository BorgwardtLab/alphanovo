"""Build the combined per-allele x model binder-count TSV that plot_logo_binder_counts.py reads.

Aggregates each model's NetMHCpan binding predictions (produced by run_binder_curve.py under
``binder_recovery/<model_dir>/<dataset>/``) into unique per-allele binder counts and ratios across the
selected datasets, for every model in DEFAULT_MODELS. Run after run_binder_curve.py has written the
per-model ``filtered_peptides.tsv`` and ``binding_predictions.tsv``.
"""

from pathlib import Path

import typer
from loguru import logger
from reference_binder_counts_data import (
    A375_ALLELES,
    BINDER_RECOVERY_DIR,
    DEFAULT_DATASETS,
    DEFAULT_MODELS,
    FIGURE_DATA_DIR,
    load_binder_counts,
)

app = typer.Typer()


@app.command()
def main(
    root: Path = typer.Option(BINDER_RECOVERY_DIR, "--root", help="Binder-recovery root with per-model outputs."),
    output: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.tsv",
        "--output",
        help="Combined per-allele binder-count TSV.",
    ),
    datasets: str = typer.Option(
        ",".join(DEFAULT_DATASETS),
        "--datasets",
        help="Comma-separated acquisition gradients to union (e.g. '3ms' for 3ms-only, '10ms,3ms' for both). "
        "The two gradients share almost no peptides, so unioning both roughly doubles the counts.",
    ),
) -> None:
    """Aggregate per-model binder counts across the selected gradient(s) and write the combined TSV."""
    dataset_list = [d.strip() for d in datasets.split(",") if d.strip()]
    counts = load_binder_counts(
        root,
        list(DEFAULT_MODELS),
        dataset_list,
        A375_ALLELES,
        percentile_dir=None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output, sep="\t", index=False)
    logger.info(f"Wrote {len(counts)} rows ({counts['model'].nunique()} models) to {output}")


if __name__ == "__main__":
    app()
