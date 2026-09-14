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

from alphanovo.utils.entrapment import classify_entrapment_proteins, combined_fdp, lower_bound_fdp, paired_fdp
from alphanovo.utils.peptides import normalize_peptide_sequence

JBMR_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark/JBMR")
OUT_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/entrapment/analysis")
DEFAULT_PANEL_PREFIX = "screened"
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
    frame = frame[frame["Stripped.Sequence"].str.len() >= MIN_LENGTH]
    sides = frame["Protein.Ids"].map(classify_entrapment_proteins)
    frame = frame.assign(
        is_entrap=[side[0] for side in sides],
        is_novel=[side[1] for side in sides],
        is_reference=[side[2] for side in sides],
        peptide=frame["Stripped.Sequence"].map(normalize_peptide_sequence),
    )
    return receipt, frame[(frame.is_entrap | frame.is_novel) & ~frame.is_reference]


def _best_pep(frame: pd.DataFrame, side: str) -> dict[str, float]:
    subset = frame[frame[side]]
    return subset.groupby("peptide")["PEP"].min().to_dict()


def _panel_side(receipt: dict, key: str) -> set[str]:
    return {p for p in map(normalize_peptide_sequence, receipt[key]) if len(p) >= MIN_LENGTH}


def sweep_panel(run_dir: Path, panel_prefix: str) -> list[dict]:
    """Evaluate every estimator across the q grid for one panel."""
    loaded = _load_panel(run_dir)
    if loaded is None:
        logger.warning("No searched panel in {}", run_dir)
        return []
    receipt, frame = loaded

    target_panel = _panel_side(receipt, "T_A")
    is_shuffled = receipt["entrap"] == "shuffled"
    pairs = (
        [
            (normalize_peptide_sequence(t), normalize_peptide_sequence(e))
            for t, e in receipt["pairs"]
            if len(normalize_peptide_sequence(t)) >= MIN_LENGTH
        ]
        if is_shuffled
        else []
    )

    def estimate(  # noqa: PLR0913
        accepted: pd.DataFrame,
        q_cut: float,
        pep_cut: float | None,
        evidence_filter: str,
        arm: str,
        entrap_panel: set[str],
    ) -> dict:
        ratio = len(entrap_panel) / len(target_panel)
        target_pep = {p: v for p, v in _best_pep(accepted, "is_novel").items() if p in target_panel}
        entrap_pep = {p: v for p, v in _best_pep(accepted, "is_entrap").items() if p in entrap_panel}
        n_target = len(target_pep)
        n_entrap = len(entrap_pep)
        without_target = over_target = None
        paired = None
        if is_shuffled:
            without_target = over_target = 0
            for target_peptide, entrap_peptide in pairs:
                if entrap_peptide not in entrap_pep:
                    continue
                if target_peptide not in target_pep:
                    without_target += 1
                elif entrap_pep[entrap_peptide] < target_pep[target_peptide]:
                    over_target += 1
            paired = paired_fdp(n_target, n_entrap, without_target, over_target)
        return {
            "panel_prefix": panel_prefix,
            "target": receipt["target"],
            "donor": receipt["entrap"],
            "arm": arm,
            "evidence_filter": evidence_filter,
            "q_cut": q_cut,
            "pep_cut": pep_cut,
            "r": ratio,
            "N_T": n_target,
            "N_E": n_entrap,
            "lower_bound": lower_bound_fdp(n_target, n_entrap),
            "combined": combined_fdp(n_target, n_entrap, ratio),
            "paired": paired,
            "N_E_without_T": without_target,
            "N_E_over_T": over_target,
        }

    arm = "shuffled" if is_shuffled else "foreign"
    entrap_panel = _panel_side(receipt, "E_A")
    rows = []
    for q_cut in sorted(set(Q_GRID)):
        accepted = frame[frame["Q.Value"] <= q_cut]
        filtered = accepted[accepted["PEP"] <= ACCEPT_PEP]
        rows.append(estimate(accepted, q_cut, None, "none", arm, entrap_panel))
        rows.append(estimate(filtered, q_cut, ACCEPT_PEP, "accept_list", arm, entrap_panel))
    logger.info("Swept {} ({} rows, {} arm)", run_dir.name, len(rows), arm)
    return rows


@app.command()
def main(
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX, help="Directory prefix of the panel generation."),
    jbmr_root: Path = typer.Option(JBMR_ROOT, help="Root holding <target>/<prefix>_<donor>/ panel directories."),
    out_dir: Path = typer.Option(OUT_DIR, help="Destination of panel_bcde_calibration.csv."),
) -> None:
    """Sweep every searched panel of one generation and write the long-form estimator table."""
    run_dirs = sorted(jbmr_root.glob(f"*/{panel_prefix}_*"))
    table = pd.DataFrame([row for run_dir in run_dirs for row in sweep_panel(run_dir, panel_prefix)])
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
