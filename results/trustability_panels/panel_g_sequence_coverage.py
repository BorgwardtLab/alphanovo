"""Sequence coverage of every accepted MPNST precursor, from the DIA raw slices.

Coverage follows the alphadia-validate rule (notebooks/src/coverage.py, the same bond
convention as alphabase fragment annotation): backbone bond i is covered when an observed
N-terminal ion of ordinal i or a C-terminal ion of ordinal nAA - i carries signal; coverage
is covered bonds over nAA - 1. The observed fragments are the XIC-integrated slices written
by panel_i_fragment_agreement.py, so the population is exactly the retention-time and
fragment-agreement panels': every accepted precursor, evaluated in its best-PEP run.
"""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

PANEL_ROOT = Path(__file__).resolve().parent
DEFAULT_WORK = PANEL_ROOT / "dia_agreement_work"

app = typer.Typer(add_completion=False)


@app.command()
def main(
    work: Path = typer.Option(DEFAULT_WORK, help="Work directory of panel_i_fragment_agreement.py."),
    out_dir: Path = typer.Option(PANEL_ROOT, help="Destination for the coverage table."),
) -> None:
    """Write per-precursor sequence coverage, canonical and novel."""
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
    table = table[["peptide", "sequence", "precursor_charge", "side", "covered_bonds", "n_bonds", "coverage"]]
    table.to_csv(out_dir / "panel_g_sequence_coverage.csv.gz", index=False)

    receipt = {
        "observed_source": str(work / "observed_all.parquet"),
        "rule": "bond i covered by observed b_i or y_(nAA-i), any fragment charge; coverage = covered / (nAA - 1)",
        "population": "every accepted precursor (q <= 0.01 and PEP <= 0.01), sliced in its best-PEP run",
        "precursors": {
            side: {
                "n": int((table.side == side).sum()),
                "median_coverage": round(float(table.loc[table.side == side, "coverage"].median()), 4),
                "full_coverage_fraction": round(float((table.loc[table.side == side, "coverage"] == 1.0).mean()), 4),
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
