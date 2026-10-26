"""Run the configured benchmark analysis for the full reference population."""

from pathlib import Path

import typer

from experiments.benchmark.analysis import run_analysis


def run(config_path: Path) -> Path:
    """Write scores, bootstrap estimates and precision curves for all references.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with independent references, model predictions, output root and
        explicit bootstrap and curve settings.

    Returns
    -------
    pathlib.Path
        Directory containing the completed analysis products.
    """
    return run_analysis(config_path)


if __name__ == "__main__":
    typer.run(run)
