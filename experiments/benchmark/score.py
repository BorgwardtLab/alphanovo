"""Run the configured benchmark analysis for the full reference population."""

from pathlib import Path
from typing import Annotated

import typer

from experiments.benchmark.analysis import run_analysis


def run(
    config_path: Path,
    dataset: Annotated[str | None, typer.Option(help="Dataset identity for a selected cohort.")] = None,
    species: Annotated[str | None, typer.Option(help="Species identity for a selected cohort.")] = None,
) -> Path:
    """Write scores, bootstrap estimates and precision curves for configured references.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with independent references, model predictions, output root and
        explicit bootstrap and curve settings.
    dataset, species : str, optional
        Select one reference cohort. Both must be supplied together.

    Returns
    -------
    pathlib.Path
        Directory containing the completed analysis products.
    """
    if (dataset is None) != (species is None):
        raise typer.BadParameter("--dataset and --species must be supplied together")
    cohort = (dataset, species) if dataset is not None and species is not None else None
    return run_analysis(config_path, cohort=cohort)


if __name__ == "__main__":
    typer.run(run)
