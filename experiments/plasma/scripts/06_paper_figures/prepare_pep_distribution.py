"""Prepare accepted DIA-hit PEP histograms and category summaries for the plasma cohort."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils.dia_report import DIAReportPolicy, accepted_biological_observations

app = typer.Typer(add_completion=False)
GROUPS = {"canonical": "Reference/shared hits", "airr": "Direct IG", "inferred_airr": "Possible IG"}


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


def _histogram(hits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    bins = 40
    if hits.empty:
        raise ValueError("No accepted hits in the selected categories")
    edges = np.linspace(0, 0.01, bins + 1)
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


def load_canonical_hits(report: Path, cascade_manifest: Path) -> tuple[pd.DataFrame, dict, dict]:
    """Read accepted report hits and join their literal peptide assignments."""
    cascade = json.loads(cascade_manifest.read_text())
    provenance = cascade_manifest.parent / "peptide_provenance.tsv"
    policy = DIAReportPolicy(**cascade["acceptance_policy"])
    columns = ["Run", "Precursor.Id", "Stripped.Sequence", "Protein.Ids", "PEP", *policy.enabled_thresholds]
    if "Decoy" in pq.read_schema(report).names:
        columns.append("Decoy")
    frame = pq.read_table(report, columns=list(dict.fromkeys(columns))).to_pandas()
    accepted = accepted_biological_observations(frame, policy)
    assignments = pd.read_csv(provenance, sep="\t", dtype=str, keep_default_na=False)
    paths = {"report": str(report.resolve()), "provenance": str(provenance.resolve())}
    return _join_hits(accepted, assignments), cascade, paths


@app.command()
def main(
    *,
    report: Path = typer.Option(..., exists=True, dir_okay=False),
    cascade_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(..., file_okay=False),
) -> None:
    """Prepare canonical accepted-hit tables for the shared Figure 4 renderer."""
    hits, cascade, paths = load_canonical_hits(report, cascade_manifest)
    histogram, summary = _histogram(hits)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    hits.to_csv(output_dir / "accepted_hits.tsv.gz", sep="\t", index=False)
    histogram.to_csv(output_dir / "histogram.tsv", sep="\t", index=False)
    summary.to_csv(output_dir / "summary.tsv", sep="\t", index=False)
    manifest = {
        "kind": "canonical_fig4_pep_distribution",
        "cascade_dir": str(cascade_manifest.parent.resolve()),
        "canonical_peptide_count": cascade["peptide_count"],
        "inputs": list(paths.values()),
        "acceptance_policy": cascade["acceptance_policy"],
        "decoy_policy": "Decoy == 0 when present",
        "unit": "Each accepted DIA report hit; no peptide aggregation",
        "categories": GROUPS,
        "normalization": "100 * bin hits / all accepted hits in the category",
        "bins": 40,
        "bin_policy": "Shared linear edges from zero to 0.01, including the right endpoint",
        "category_policy": "Final exclusive cascade, literal peptide join; canonical includes contaminants",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Prepared {} accepted hits to {}", len(hits), output_dir)


if __name__ == "__main__":
    app()
