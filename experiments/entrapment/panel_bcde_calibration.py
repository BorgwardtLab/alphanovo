"""Sweep the DIA-NN q-value threshold over one generation of entrapment panels, for panels b-e.

The estimators are defined in Wen et al., Nature Methods 22, 1454--1463 (2025),
doi:10.1038/s41592-025-02719-x: the lower bound (equation 2), the combined upper
bound (equation 1), and the paired upper bound (equation 4). The paired estimator
needs a one-to-one target/entrapment pairing and therefore exists only for the
shuffled arm, where each appended target peptide carries its own shuffle.

Discoveries are counted per appended peptide, not per precursor row: the panel
appends peptide records, so a peptide identified at several charges is one
discovery. Rows whose protein assignment also contains an original reference
protein are dropped, because such an identification is explained by the reference
proteome and is not evidence about the extension.

Ranking for the paired estimator uses PEP rather than Q.Value. Q.Value is a
set-level average and ties heavily at the reported grid, which would silently
collapse the "entrapment outranks its pair" term that the paired estimator
depends on.

Each threshold is evaluated twice: on the reported q-value alone, and with the per-peptide
filter PEP <= 1% that is this pipeline's acceptance rule, fixed whatever the threshold.

Besides the per-panel table, the sweep writes within-search bootstrap intervals of the mean
estimate over the nine panels of each arm (:mod:`alphanovo.entrapment.intervals`).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from pyprojroot import here

from alphanovo.entrapment.estimators import (
    PanelDiscoveries,
    flag_entrapment_hits,
    panel_discoveries,
    panel_estimates,
    panel_pairs,
    panel_sides,
)
from alphanovo.entrapment.intervals import mean_fdp_intervals
from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from alphanovo.utils.bootstrap import BootstrapSettings
from experiments.entrapment.build import INTACT_PANEL_PREFIX, PATHS
from experiments.entrapment.calibration import INTERVAL_REPLICATES

DEFAULT_PANEL_ROOT = PATHS["panel_root"]
OUT_DIR = here() / "results" / "entrapment" / INTACT_PANEL_PREFIX
MIN_LENGTH = 9
ACCEPT_PEP = 0.01
Q_GRID = np.concatenate([np.geomspace(1e-4, 0.1, 40), [0.01]])
CONDITIONS = pd.DataFrame(
    [
        {"evidence_filter": evidence_filter, "q_cut": q_cut, "pep_cut": pep_cut}
        for q_cut in sorted(set(Q_GRID))
        for evidence_filter, pep_cut in (("none", None), ("accept_list", ACCEPT_PEP))
    ]
)
COLUMNS = ["Q.Value", "PEP", "Protein.Ids", "Stripped.Sequence"]

app = typer.Typer(add_completion=False)


def _load_panel(run_dir: Path) -> tuple[dict, pd.DataFrame] | None:
    receipt_path = run_dir / "entrapment_sets.json"
    reports = sorted(run_dir.glob("search_*_diann/report.parquet"))
    if not receipt_path.is_file() or not reports:
        return None
    if len(reports) != 1:
        raise ValueError(f"Expected one DIA-NN report in {run_dir}, found {len(reports)}")
    receipt = json.loads(receipt_path.read_text())
    frame = pd.read_parquet(reports[0], columns=COLUMNS)
    return receipt, flag_entrapment_hits(frame, frame["Protein.Ids"], frame["Stripped.Sequence"], MIN_LENGTH)


def sweep_panel(run_dir: Path, panel_prefix: str, max_length: int) -> tuple[list[dict], PanelDiscoveries] | None:
    """Evaluate every estimator across the q grid for one panel.

    Returns the table rows and the discoveries behind them, one column per row of
    :data:`CONDITIONS`, or None when the panel has not been searched.
    """
    loaded = _load_panel(run_dir)
    if loaded is None:
        logger.warning("No searched panel in {}", run_dir)
        return None
    receipt, frame = loaded
    target_panel, entrap_panel = panel_sides(receipt, MIN_LENGTH, max_length)
    pairs = panel_pairs(receipt, MIN_LENGTH, max_length)
    arm = "shuffled" if receipt["entrap"] == "shuffled" else "foreign"
    accepted_sets = []
    for condition in CONDITIONS.itertuples():
        accepted = frame[frame["Q.Value"] <= condition.q_cut]
        if condition.evidence_filter == "accept_list":
            accepted = accepted[accepted["PEP"] <= condition.pep_cut]
        accepted_sets.append(accepted)
    discoveries = panel_discoveries(accepted_sets, target_panel, entrap_panel, pairs, "PEP", higher_is_better=False)
    rows = [
        {
            "panel_prefix": panel_prefix,
            "target": receipt["target"],
            "donor": receipt["entrap"],
            "arm": arm,
            "evidence_filter": condition["evidence_filter"],
            "q_cut": condition["q_cut"],
            "pep_cut": condition["pep_cut"],
            **estimate,
        }
        for condition, estimate in zip(CONDITIONS.to_dict("records"), panel_estimates(discoveries), strict=True)
    ]
    logger.info("Swept {} ({} rows, {} arm)", run_dir.name, len(rows), arm)
    return rows, discoveries


@app.command()
def main(
    panel_prefix: str = typer.Option(INTACT_PANEL_PREFIX, help="Directory prefix of the panel generation."),
    panel_root: Path = typer.Option(
        DEFAULT_PANEL_ROOT, help="Root holding <target>/<prefix>_<donor>/ panel directories."
    ),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination of the calibration and interval tables."),
    max_length: int = typer.Option(
        SEARCHABLE_MAX_LENGTH, help="Longest counted peptide; the appended entries are searched intact."
    ),
    confidence_level: float = typer.Option(0.95, help="Coverage of the within-search bootstrap intervals."),
) -> None:
    """Sweep every searched panel of one generation and write the estimator and interval tables."""
    run_dirs = sorted(panel_root.glob(f"*/{panel_prefix}_*"))
    swept = [result for run_dir in run_dirs if (result := sweep_panel(run_dir, panel_prefix, max_length)) is not None]
    table = pd.DataFrame([row for rows, _ in swept for row in rows])
    settings = BootstrapSettings(replicates=INTERVAL_REPLICATES, confidence_level=confidence_level)
    intervals = pd.concat(
        [
            mean_fdp_intervals(
                [discoveries for rows, discoveries in swept if rows[0]["arm"] == arm],
                CONDITIONS[["evidence_filter", "q_cut"]],
                settings,
            ).assign(arm=arm)
            for arm in sorted(table.arm.unique())
        ],
        ignore_index=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "panel_bcde_calibration.csv"
    intervals_path = out_dir / "panel_bcde_intervals.csv"
    table.to_csv(out_path, index=False)
    intervals.to_csv(intervals_path, index=False)

    at_one_pct = table[table.q_cut == 0.01]
    logger.info(
        "At q<=0.01:\n{}",
        at_one_pct.groupby(["arm", "evidence_filter"])[["lower_bound", "combined", "paired"]]
        .mean()
        .round(3)
        .to_string(),
    )
    logger.info("Wrote {} ({} rows) and {}", out_path, len(table), intervals_path)


if __name__ == "__main__":
    app()
