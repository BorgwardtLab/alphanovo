"""Record the DIA fragment evidence for panels g and i, and correlate it with the library."""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from experiments.trustability.mpnst_inputs import best_precursors, load_report, population_table, predicted_grids

app = typer.Typer(add_completion=False)


def fragment_agreement_table(
    best: pd.DataFrame, observed: pd.DataFrame, predicted: pd.DataFrame, min_shared: int
) -> pd.DataFrame:
    """Correlate measured b/y fragments with the recorded no-loss library intensities.

    Parameters
    ----------
    best : pd.DataFrame
        Selected precursor spellings, runs and population assignments.
    observed : pd.DataFrame
        Measured fragment intensities for the selected precursor/run combinations.
    predicted : pd.DataFrame
        Recorded library fragment predictions.
    min_shared : int
        Minimum shared fragments required to report correlation.

    Returns
    -------
    pd.DataFrame
        The precursors with at least ``min_shared`` shared fragments, their shared count and Pearson r.
    """
    shared = observed.merge(
        predicted.rename(columns={"series": "kind"}),
        on=["sequence", "precursor_charge", "kind", "fragment_charge", "number"],
        validate="one_to_one",
    )
    correlations = (
        shared.groupby(["sequence", "precursor_charge"])
        .apply(
            lambda group: pd.Series({"n_shared": len(group), "pearson": group.measured.corr(group.predicted)}),
            include_groups=False,
        )
        .reset_index()
        .astype({"n_shared": int})
    )
    table = best.rename(columns={"charge": "precursor_charge"}).merge(
        correlations, on=["sequence", "precursor_charge"], validate="one_to_one"
    )
    return table[table.n_shared >= min_shared]


@app.command()
def prep(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Write the accepted-precursor list, a run-filtered report copy, and the predicted grid."""
    cfg = load_config(config)["mpnst"]
    inputs, work = cfg["inputs"], cfg["outputs"]["work"]
    work.mkdir(parents=True, exist_ok=True)
    accepted = load_report(inputs["report"], population_table(inputs["figure6_config"]), cfg["settings"])
    best = best_precursors(accepted)
    best.to_parquet(work / "accepted.parquet")
    logger.info("{} precursors over {} runs", len(best), best.Run.nunique())

    full = pd.read_parquet(inputs["report"])
    mini = full[full.Run.isin(best.Run.unique())]
    mini.to_parquet(work / "mini_report.parquet")
    logger.info("Mini report: {} rows", len(mini))

    predicted = predicted_grids(inputs["speclib"], set(best.sequence.unique()))
    predicted.to_parquet(work / "predicted_grid.parquet")
    logger.info("Predicted grid: {} rows", len(predicted))


@app.command()
def merge(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Combine the sliced parts into observed_all.parquet."""
    work = load_config(config)["mpnst"]["outputs"]["work"]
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
