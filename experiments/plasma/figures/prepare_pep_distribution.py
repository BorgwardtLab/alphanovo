"""Prepare accepted DIA-hit PEP histograms and category summaries for the plasma cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
import typer

from experiments.plasma.accepted_report import read_accepted_report
from experiments.plasma.protein_origins import split_entrapment_observations
from experiments.plasma.provenance.provenance_common import load_config

GROUPS = {"reference": "Reference/shared hits", "airr": "Donor BCR sequencing", "inferred_airr": "Possible IG"}


def _join_hits(report: pd.DataFrame, provenance: pd.DataFrame) -> pd.DataFrame:
    if provenance.peptide.isna().any() or provenance.peptide.duplicated().any():
        raise ValueError("Provenance must contain one assignment per literal peptide")
    if report.duplicated(["Run", "Precursor.Id"]).any():
        raise ValueError("Expected unique DIA run/precursor hits")
    joined = report.merge(
        provenance[["peptide", "provenance"]],
        left_on="Stripped.Sequence",
        right_on="peptide",
        how="left",
        validate="many_to_one",
    )
    if joined.provenance.isna().any():
        raise ValueError("Accepted DIA hits lack a provenance assignment")
    values = joined.PEP.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("PEP must be a finite probability")
    joined["PEP"] = values
    assert len(joined) == len(report)
    selected = joined.loc[joined.provenance.isin(GROUPS)].copy()
    assert len(selected) <= len(joined)
    return selected


def _histogram(hits: pd.DataFrame, pep_limit: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    bins = 40
    if hits.empty:
        raise ValueError("No accepted hits in the selected categories")
    edges = np.linspace(0, pep_limit, bins + 1)
    rows, summaries = [], []
    for category, label in GROUPS.items():
        selection = hits.loc[hits.provenance.eq(category)]
        if selection.empty:
            raise ValueError(f"No accepted hits for {label}")
        counts, _ = np.histogram(selection.PEP, bins=edges)
        assert counts.sum() == len(selection)
        rows.append(
            pd.DataFrame(
                {
                    "category": category,
                    "left": edges[:-1],
                    "right": edges[1:],
                    "hits": counts,
                    "percent": counts / len(selection) * 100,
                }
            )
        )
        summaries.append(
            {
                "category": category,
                "label": label,
                "hits": len(selection),
                "peptides": selection.peptide.nunique(),
                "min_pep": selection.PEP.min(),
                "median_pep": selection.PEP.median(),
                "max_pep": selection.PEP.max(),
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summaries)


def run(config: dict) -> None:
    """Write the accepted hits, PEP histograms and per-category summary for Figure 4."""
    accepted, _ = split_entrapment_observations(
        read_accepted_report(
            Path(config["projection"]["report_path"]),
            config["acceptance_policy"],
            ["Run", "Precursor.Id", "Protein.Ids", "Stripped.Sequence", "PEP"],
        )
    )
    assignments = pd.read_csv(
        Path(config["provenance"]["output_dir"]) / "peptide_provenance.tsv",
        sep="\t",
        usecols=["peptide", "provenance"],
        keep_default_na=False,
    )
    assignments["provenance"] = assignments.provenance.replace({"canonical": "reference"})
    hits = _join_hits(accepted, assignments)
    histogram, summary = _histogram(hits, config["acceptance_policy"]["pep_value_max"])
    output_dir = Path(config["figure_inputs_dir"]) / "pep_distribution"
    output_dir.mkdir(parents=True, exist_ok=True)
    hits.to_csv(output_dir / "accepted_hits.tsv.gz", sep="\t", index=False)
    histogram.to_csv(output_dir / "histogram.tsv", sep="\t", index=False)
    summary.to_csv(output_dir / "summary.tsv", sep="\t", index=False)


def main(config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"))) -> None:
    """Write the PEP distribution for the configured plasma analysis."""
    run(load_config(config_path))


if __name__ == "__main__":
    typer.run(main)
