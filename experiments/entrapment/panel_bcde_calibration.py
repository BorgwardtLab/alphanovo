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
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.entrapment.build import INTACT_PANEL_PREFIX, SEARCHABLE_MAX_LENGTH
from experiments.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides

DEFAULT_PANEL_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark/JBMR")
OUT_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/entrapment/analysis") / INTACT_PANEL_PREFIX
MIN_LENGTH = 9
ACCEPT_PEP = 0.01
Q_GRID = np.concatenate([np.geomspace(1e-4, 0.1, 40), [0.01]])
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


def sweep_panel(run_dir: Path, panel_prefix: str, max_length: int) -> list[dict]:
    """Evaluate every estimator across the q grid for one panel."""
    loaded = _load_panel(run_dir)
    if loaded is None:
        logger.warning("No searched panel in {}", run_dir)
        return []
    receipt, frame = loaded
    target_panel, entrap_panel = panel_sides(receipt, MIN_LENGTH, max_length)
    pairs = panel_pairs(receipt, MIN_LENGTH, max_length)
    arm = "shuffled" if receipt["entrap"] == "shuffled" else "foreign"
    rows = []
    for q_cut in sorted(set(Q_GRID)):
        accepted = frame[frame["Q.Value"] <= q_cut]
        for evidence_filter, pep_cut, subset in (
            ("none", None, accepted),
            ("accept_list", ACCEPT_PEP, accepted[accepted["PEP"] <= ACCEPT_PEP]),
        ):
            rows.append(
                {
                    "panel_prefix": panel_prefix,
                    "target": receipt["target"],
                    "donor": receipt["entrap"],
                    "arm": arm,
                    "evidence_filter": evidence_filter,
                    "q_cut": q_cut,
                    "pep_cut": pep_cut,
                    **estimate_panel(subset, target_panel, entrap_panel, pairs, "PEP", higher_is_better=False),
                }
            )
    logger.info("Swept {} ({} rows, {} arm)", run_dir.name, len(rows), arm)
    return rows


@app.command()
def main(
    panel_prefix: str = typer.Option(INTACT_PANEL_PREFIX, help="Directory prefix of the panel generation."),
    panel_root: Path = typer.Option(
        DEFAULT_PANEL_ROOT, help="Root holding <target>/<prefix>_<donor>/ panel directories."
    ),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination of panel_bcde_calibration.csv."),
    max_length: int = typer.Option(
        SEARCHABLE_MAX_LENGTH, help="Longest counted peptide; the appended entries are searched intact."
    ),
) -> None:
    """Sweep every searched panel of one generation and write the long-form estimator table."""
    run_dirs = sorted(panel_root.glob(f"*/{panel_prefix}_*"))
    table = pd.DataFrame([row for run_dir in run_dirs for row in sweep_panel(run_dir, panel_prefix, max_length)])
    out_path = out_dir / "panel_bcde_calibration.csv"
    table.to_csv(out_path, index=False)

    at_one_pct = table[table.q_cut == 0.01]
    logger.info(
        "At q<=0.01:\n{}",
        at_one_pct.groupby(["arm", "evidence_filter"])[["lower_bound", "combined", "paired"]]
        .mean()
        .round(3)
        .to_string(),
    )
    logger.info("Wrote {} ({} rows)", out_path, len(table))


if __name__ == "__main__":
    app()
