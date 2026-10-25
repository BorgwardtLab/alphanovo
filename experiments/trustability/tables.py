"""Recalculate Figure 3 summaries from the updated population and existing DIA evidence."""

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from experiments.trustability.mpnst_inputs import load_report
from experiments.trustability.panel_g_sequence_coverage import coverage_table
from experiments.trustability.panel_hj_rt_cv import cv_table, retention_time_table
from experiments.trustability.panel_i_fragment_agreement import fragment_agreement_table


def require_coverage(required: pd.DataFrame, available: pd.DataFrame, keys: list[str], output: Path) -> None:
    """Report missing evidence keys and stop before producing an incomplete summary.

    Parameters
    ----------
    required : pd.DataFrame
        Selected precursor or fragment identifiers.
    available : pd.DataFrame
        Recorded evidence identifiers.
    keys : list of str
        Columns identifying the evidence, including run and spelling when relevant.
    output : Path
        Coverage report written even when evidence is missing.
    """
    coverage = (
        required[keys].drop_duplicates().merge(available[keys].drop_duplicates(), on=keys, how="left", indicator=True)
    )
    missing = coverage.loc[coverage._merge.eq("left_only"), keys]
    missing.to_csv(output, index=False)
    if not missing.empty:
        raise ValueError(
            f"Missing evidence for {len(missing)} of {len(coverage)} selections; complete coverage report: {output}"
        )


def main(
    config: Path = typer.Option(
        Path(__file__).parents[1] / "dark_immunopeptidome/figures.yaml", exists=True, dir_okay=False
    ),
) -> None:
    """Regenerate Figure 3 tables without new extraction, prediction or search jobs."""
    cfg = load_config(config)["figure3"]
    inputs, settings = cfg["inputs"], cfg["settings"]
    output = cfg["outputs"]["tables"]
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / "tables.log")
    report = load_report(inputs["report"], inputs["detections"], settings["max_pep"], settings["min_length"])
    best = report.loc[
        report.groupby(["peptide", "Precursor.Charge"]).PEP.idxmin(),
        ["Run", "sequence", "peptide", "Precursor.Charge", "side", "origin", "PEP", "Q.Value"],
    ].rename(columns={"Precursor.Charge": "charge"})
    recorded = pd.read_parquet(inputs["accepted"])
    require_coverage(best, recorded, ["Run", "sequence", "charge"], output / "missing_recorded_selections.csv")
    selected = best.rename(columns={"charge": "precursor_charge"})
    observed = pd.read_parquet(inputs["observed"]).rename(columns={"run": "Run"})
    keys = ["Run", "sequence", "precursor_charge"]
    require_coverage(selected, observed, keys, output / "missing_measured_fragments.csv")
    observed = observed.merge(selected[keys], on=keys, how="inner", validate="many_to_one")
    predicted = pd.read_parquet(inputs["predicted"])
    require_coverage(selected, predicted, ["sequence", "precursor_charge"], output / "missing_library_fragments.csv")
    rt = retention_time_table(report, inputs["speclib"])
    require_coverage(rt, rt.loc[rt.library_rt.notna()], ["sequence", "charge"], output / "missing_library_rt.csv")
    agreement, excluded = fragment_agreement_table(best, observed, predicted, settings["min_shared_fragments"])
    outputs = {
        "panel_g_sequence_coverage": coverage_table(best, observed),
        "panel_h_rt": rt,
        "panel_i_fragment_agreement": agreement,
        "panel_j_cv": cv_table(report, settings["min_cv_runs"]),
    }
    for name, table in outputs.items():
        table.to_csv(output / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    excluded.to_csv(output / "fragment_agreement_exclusions.csv", index=False)
    summary = {name: table.groupby("side").size().to_dict() for name, table in outputs.items()}
    (output / "population_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Figure 3 counts: {}", summary)


if __name__ == "__main__":
    typer.run(main)
