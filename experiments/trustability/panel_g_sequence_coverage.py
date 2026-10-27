"""Backbone bond coverage from the DIA fragments of each precursor's best-PEP run."""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from experiments.trustability.mpnst_inputs import acceptance_rule

app = typer.Typer(add_completion=False)


@app.command()
def main(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Write per-precursor sequence coverage, canonical and appended."""
    cfg = load_config(config)["mpnst"]
    work, out_dir = cfg["outputs"]["work"], cfg["outputs"]["tables"]
    out_dir.mkdir(parents=True, exist_ok=True)
    best = pd.read_parquet(work / "accepted.parquet")
    observed = pd.read_parquet(work / "observed_all.parquet")

    observed = observed[observed.kind.isin(["b", "y"])].copy()
    length = observed.sequence.str.len()
    observed["bond"] = observed.number.where(observed.kind == "b", length - observed.number)
    observed = observed[(observed.bond >= 1) & (observed.bond <= length - 1)]

    covered = (
        observed.drop_duplicates(["sequence", "precursor_charge", "bond"])
        .groupby(["sequence", "precursor_charge"])
        .size()
        .rename("covered_bonds")
        .reset_index()
    )
    covered["n_bonds"] = covered.sequence.str.len() - 1
    covered["coverage"] = covered.covered_bonds / covered.n_bonds

    table = best.rename(columns={"charge": "precursor_charge"}).merge(
        covered, on=["sequence", "precursor_charge"], how="left"
    )
    table["coverage"] = table.coverage.fillna(0.0)
    table = table[["peptide", "sequence", "precursor_charge", "side", "origin", "covered_bonds", "n_bonds", "coverage"]]
    table.to_csv(out_dir / "panel_g_sequence_coverage.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    receipt = {
        "observed_source": str(work / "observed_all.parquet"),
        "rule": "bond i covered by observed b_i or y_(nAA-i), any fragment charge; coverage = covered / (nAA - 1)",
        "population": acceptance_rule(cfg["settings"]) + "; each precursor sliced in its best-PEP run",
        "precursors": {
            side: {
                "n": int((table.side == side).sum()),
                "median_coverage": round(float(table.loc[table.side == side, "coverage"].median()), 4),
                "full_coverage_fraction": round(float((table.loc[table.side == side, "coverage"] == 1.0).mean()), 4),
                "zero_coverage_fraction": round(float((table.loc[table.side == side, "coverage"] == 0.0).mean()), 4),
            }
            for side in ("canonical", "appended")
        },
    }
    (out_dir / "panel_g_sequence_coverage_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("{}", receipt["precursors"])


if __name__ == "__main__":
    app()
