"""Run the shared benchmark analysis for one explicitly declared species cohort."""

from pathlib import Path
from typing import Annotated

import typer

from experiments.benchmark.analysis import run_analysis


def run(
    config_path: Path,
    dataset: Annotated[str, typer.Option(help="Dataset identity in the configured reference table.")],
    species: Annotated[str, typer.Option(help="Species identity in the configured reference table.")],
) -> Path:
    """Write complete analysis products for every reference in one species cohort.

    Parameters
    ----------
    config_path : pathlib.Path
        Analysis YAML with independent references and explicit scientific settings.
    dataset, species : str
        Exact cohort identities. Prediction availability never selects references.

    Returns
    -------
    pathlib.Path
        Products under ``output_root/species/dataset/species``.
    """
    return run_analysis(config_path, cohort=(dataset, species))


if __name__ == "__main__":
    typer.run(run)
