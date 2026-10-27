"""Prepare and merge the DIA fragment evidence for manuscript panels g and i."""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from experiments.trustability.mpnst_inputs import acceptance_rule, load_report, normalize_il, predicted_grids

app = typer.Typer(add_completion=False)


@app.command()
def prep(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Write the accepted-precursor list, a run-filtered report copy, and the predicted grid."""
    cfg = load_config(config)["mpnst"]
    inputs, work = cfg["inputs"], cfg["outputs"]["work"]
    work.mkdir(parents=True, exist_ok=True)
    accepted = load_report(inputs["report"], inputs["detections"], cfg["settings"])
    # One row per I/L-normalised peptide and charge, the key the RT panel uses, so the panels
    # share one universe; the best-PEP spelling in its best-PEP run is the one sliced.
    best = accepted.loc[accepted.groupby(["peptide", "Precursor.Charge"]).PEP.idxmin()]
    best = best[["Run", "sequence", "peptide", "Precursor.Charge", "side", "origin", "PEP", "Q.Value"]].rename(
        columns={"Precursor.Charge": "charge"}
    )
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
    """Combine the parts, correlate b/y no-loss against the library, write the panel CSV."""
    cfg = load_config(config)["mpnst"]
    work, out_dir = cfg["outputs"]["work"], cfg["outputs"]["tables"]
    min_shared_fragments = cfg["settings"]["min_shared_fragments"]
    out_dir.mkdir(parents=True, exist_ok=True)
    best = pd.read_parquet(work / "accepted.parquet")
    predicted = pd.read_parquet(work / "predicted_grid.parquet").rename(columns={"series": "kind"})
    parts = sorted(work.glob("observed_part_*.parquet"))
    observed = pd.concat([pd.read_parquet(path) for path in parts], ignore_index=True).drop_duplicates(
        ["sequence", "precursor_charge", "kind", "number", "fragment_charge"]
    )
    observed.to_parquet(work / "observed_all.parquet")
    sliced_runs = set(observed.run.unique())
    missing_runs = sorted(set(best.Run.unique()) - sliced_runs)
    if missing_runs:
        raise ValueError(f"Runs without slices: {missing_runs}")

    by_kind = observed.groupby("kind").agg(fragment_rows=("measured", "size"), median_signal=("measured", "median"))
    logger.info("Measured signal by ion kind:\n{}", by_kind.round(4).to_string())

    shared = observed.merge(predicted, on=["sequence", "precursor_charge", "kind", "fragment_charge", "number"])
    table = (
        shared.groupby(["sequence", "precursor_charge"])
        .apply(
            lambda group: pd.Series({"n_shared": len(group), "pearson": group.measured.corr(group.predicted)}),
            include_groups=False,
        )
        .reset_index()
    )
    table = table[table.n_shared >= min_shared_fragments]
    table["peptide"] = table.sequence.map(normalize_il)
    table = table.merge(
        best[["peptide", "charge", "side", "origin", "Run", "PEP", "Q.Value"]].rename(
            columns={"charge": "precursor_charge"}
        ),
        on=["peptide", "precursor_charge"],
        how="left",
    )
    table = table.drop_duplicates(["peptide", "precursor_charge"])
    table.to_csv(out_dir / "panel_i_fragment_agreement.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    receipt = {
        "acceptance_rule": acceptance_rule(cfg["settings"]),
        "measured_side": "XIC-integrated fragment intensity from the DIA raw (alphadia-validate slicing)",
        "predicted_side": "search library Relative.Intensity (b/y noloss; the library carries nothing else)",
        "min_shared_fragments": min_shared_fragments,
        "precursor_rule": "each accepted precursor once, in its best-PEP run",
        "parts": [str(path) for path in parts],
        "runs_sliced": sorted(sliced_runs),
        "runs_missing": missing_runs,
        "measured_rows_by_kind": {kind: int(count) for kind, count in by_kind.fragment_rows.items()},
        "precursors": {
            side: {
                "n": int((table.side == side).sum()),
                "median_pearson": round(float(table.loc[table.side == side, "pearson"].median()), 4),
            }
            for side in ("canonical", "appended")
        },
    }
    (out_dir / "panel_i_fragment_agreement_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Wrote panel_i_fragment_agreement.csv.gz ({} precursors)", len(table))


if __name__ == "__main__":
    app()
