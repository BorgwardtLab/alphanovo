"""Compute ablation recall intervals and render the forest and beam-curve figures."""

from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.bootstrap import BootstrapSettings
from alphanovo.utils.figures.layout import save_artwork
from alphanovo.utils.logging import configure_logging
from experiments.ablations.figures.beam_curve import render_beam_curve
from experiments.ablations.figures.forest import render_forest
from experiments.ablations.figures.recall import recall_intervals

app = typer.Typer(no_args_is_help=True)


@app.command()
def recall(
    study_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option(help="Destination CSV of recall intervals.")],
    replicates: int = 2000,
    seed: int = 42,
) -> None:
    """Estimate recall and paired bootstrap intervals for every evaluated row."""
    configure_logging(output.with_suffix(".log"))
    intervals = recall_intervals(study_root, BootstrapSettings(replicates=replicates, seed=seed))
    output.parent.mkdir(parents=True, exist_ok=True)
    intervals.to_csv(output, index=False)
    logger.info("Wrote {} recall intervals to {}", len(intervals), output)


@app.command()
def render(
    intervals: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option(file_okay=False)],
) -> None:
    """Render the forest and beam-curve figures from saved recall intervals."""
    table = pd.read_csv(intervals)
    for name, renderer in (("forest", render_forest), ("beam_curve", render_beam_curve)):
        fig = renderer(table)
        save_artwork(fig, output_root / f"{name}.pdf")
        plt.close(fig)
        logger.info("Saved {}", output_root / f"{name}.pdf")


if __name__ == "__main__":
    app()
