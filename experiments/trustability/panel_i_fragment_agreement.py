"""Record the DIA fragment evidence for panels g and i, and correlate it with the library."""

from pathlib import Path
from typing import cast

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf

from experiments.trustability.mpnst_inputs import best_precursors, load_report, predicted_grids

app = typer.Typer(add_completion=False)


def fragment_agreement_table(best: pd.DataFrame, observed: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Correlate every recorded no-loss library fragment with its measured b/y intensity.

    The slicer extracts its own AlphaPeptDeep prediction above an intensity floor and keeps
    fragments with a positive extracted area. A library fragment without a measured row
    therefore either had no signal or was not extracted, and it enters the correlation as
    zero. Every selected precursor gets a value, and a missing library fragment lowers it.

    Parameters
    ----------
    best : pd.DataFrame
        Selected precursor spellings, runs and population assignments.
    observed : pd.DataFrame
        Measured fragment intensities for the selected precursor/run combinations.
    predicted : pd.DataFrame
        Recorded library fragment predictions.

    Returns
    -------
    pd.DataFrame
        The selected precursors with their library fragment count, the count with signal and Pearson r.
    """
    selected = best.rename(columns={"charge": "precursor_charge"})
    fragments = (
        predicted.rename(columns={"series": "kind"})
        .merge(selected[["sequence", "precursor_charge"]], on=["sequence", "precursor_charge"])
        .merge(
            observed[["sequence", "precursor_charge", "kind", "fragment_charge", "number", "measured"]],
            on=["sequence", "precursor_charge", "kind", "fragment_charge", "number"],
            how="left",
            validate="one_to_one",
        )
    )
    fragments["with_signal"] = fragments.measured.notna()
    fragments["measured"] = fragments.measured.fillna(0.0)
    correlations = (
        fragments.groupby(["sequence", "precursor_charge"])
        .apply(
            lambda group: pd.Series(
                {
                    "n_library": len(group),
                    "n_with_signal": group.with_signal.sum(),
                    "pearson": group.measured.corr(group.predicted),
                }
            ),
            include_groups=False,
        )
        .reset_index()
        .astype({"n_library": int, "n_with_signal": int})
    )
    return selected.merge(correlations, on=["sequence", "precursor_charge"], validate="one_to_one")


@app.command()
def prep(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Write the accepted-precursor list, a run-filtered report copy, and the predicted grid."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem)
    cfg = cast("dict", OmegaConf.to_container(figures.mpnst, resolve=True))
    inputs, work = cfg["inputs"], Path(cfg["outputs"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    accepted = load_report(Path(inputs["report"]), Path(inputs["detections"]), cfg["settings"])
    best = best_precursors(accepted)
    best.to_parquet(work / "accepted.parquet")
    logger.info("{} precursors over {} runs", len(best), best.Run.nunique())

    full = pd.read_parquet(inputs["report"])
    mini = full[full.Run.isin(best.Run.unique())]
    mini.to_parquet(work / "mini_report.parquet")
    logger.info("Mini report: {} rows", len(mini))

    predicted = predicted_grids(Path(inputs["speclib"]), set(best.sequence.unique()))
    predicted.to_parquet(work / "predicted_grid.parquet")
    logger.info("Predicted grid: {} rows", len(predicted))


@app.command()
def merge(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Combine the sliced parts into observed_all.parquet."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        work = Path(compose(config.stem).mpnst.outputs.work)
    best = pd.read_parquet(work / "accepted.parquet")
    parts = sorted(work.glob("observed_part_*.parquet"))
    observed = pd.concat([pd.read_parquet(path) for path in parts], ignore_index=True).drop_duplicates(
        ["sequence", "precursor_charge", "kind", "number", "fragment_charge"]
    )
    missing_runs = sorted(set(best.Run.unique()) - set(observed.run.unique()))
    if missing_runs:
        raise ValueError(f"Runs without slices: {missing_runs}")
    observed.to_parquet(work / "observed_all.parquet")
    by_kind = observed.groupby("kind").agg(fragment_rows=("measured", "size"), median_signal=("measured", "median"))
    logger.info("Measured signal by ion kind:\n{}", by_kind.round(4).to_string())


if __name__ == "__main__":
    app()
