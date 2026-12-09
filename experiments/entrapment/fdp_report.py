"""Score the false discovery proportion of the cross-species entrapment panels.

``stack`` reports FDP at each stage of the filter cascade: the panel as built,
then the contaminant screen, then the per-identification accept-list. Every
panel member reachable to the reference FASTA or the contaminant databases is
attributed to it at build time, so the FDP reported here is that of the
genuinely novel remainder, and the contaminant stage is a residual check.

Foreign panels are scored with the combined estimator; shuffled panels carry a
one-to-one pairing and additionally get the tighter paired estimator.

The command reads search reports under each panel's output directory and writes one CSV
of per-panel rows.
"""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from alphanovo.entrapment.panels import MASS_EQUIV_MAX_SUBSTITUTIONS
from alphanovo.utils.dia_report import read_diann_report
from alphanovo.utils.fasta_mapping import load_reference_fasta
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, find_mass_equivalent_matches
from experiments.entrapment.build import DEFAULT_CONTAMINANT_FASTAS, DEFAULT_OUTPUT_ROOT

REPORT_COLUMNS = [
    "PEP",
    "Protein.Ids",
    "Stripped.Sequence",
]
app = typer.Typer(add_completion=False)


def _panels(output_root: Path, panel_glob: str) -> list[tuple[dict, Path]]:
    found = []
    for receipt_path in sorted(output_root.glob(f"*/{panel_glob}/entrapment_sets.json")):
        receipt = json.loads(receipt_path.read_text())
        reports = sorted(receipt_path.parent.glob("search_*_diann/report.parquet"))
        if not reports:
            logger.warning("No search report yet for {}", receipt_path.parent)
            continue
        found.append((receipt, reports[0]))
    if not found:
        raise ValueError(f"No searched panels under {output_root} matching {panel_glob}")
    return found


def _hits(report_path: Path, min_length: int) -> pd.DataFrame:
    frame, _ = read_diann_report(report_path, REPORT_COLUMNS, fdr_columns=("Q.Value",))
    return flag_entrapment_hits(frame, frame["Protein.Ids"], frame["Stripped.Sequence"], min_length)


@app.command("stack")
def stack(  # noqa: PLR0913
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    out_csv: Path = typer.Option(Path("fdp_stack.csv"), help="Destination for the per-panel rows."),
    panel_glob: str = typer.Option("entrapment_*", help="Panel directory pattern under each target."),
    min_length: int = typer.Option(9),
    max_length: int | None = typer.Option(
        None, help="Longest counted peptide when appended entries are searched intact; omit for digested panels."
    ),
    q_value: float = typer.Option(0.01),
    pep: float = typer.Option(0.01, help="Accept-list posterior error probability ceiling."),
    max_substitutions: int = typer.Option(
        MASS_EQUIV_MAX_SUBSTITUTIONS,
        help="Substitutions composed for the contaminant screen.",
    ),
    chunk: int = typer.Option(1200, help="Panel members expanded per search batch."),
) -> None:
    """Report FDP for the panel, the contaminant screen, and the accept-list."""
    contaminants = load_reference_fasta(list(DEFAULT_CONTAMINANT_FASTAS))
    rows = []

    for receipt, report_path in _panels(output_root, panel_glob):
        target_name = receipt["target"]
        target_panel, entrap_panel = panel_sides(receipt, min_length, max_length)
        pairs = panel_pairs(receipt, min_length, max_length)
        contaminated_target = find_mass_equivalent_matches(
            target_panel,
            contaminants,
            options=MassEquivalentSearchOptions(
                max_substitutions=max_substitutions,
                include_exact=True,
                chunk_size=chunk,
            ),
        )
        contaminated_entrap = find_mass_equivalent_matches(
            entrap_panel,
            contaminants,
            options=MassEquivalentSearchOptions(
                max_substitutions=max_substitutions,
                include_exact=True,
                chunk_size=chunk,
            ),
        )

        frame = _hits(report_path, min_length)
        frame = frame[frame["Q.Value"] <= q_value]
        accepted = frame[frame["PEP"] <= pep]
        baseline = len(set(frame.loc[frame.is_novel, "peptide"]) & target_panel)

        stages = (
            ("panel", frame, target_panel, entrap_panel),
            ("contaminants", frame, target_panel - contaminated_target, entrap_panel - contaminated_entrap),
            ("accept_list", accepted, target_panel - contaminated_target, entrap_panel - contaminated_entrap),
        )
        for stage, subset, targets, entraps in stages:
            # A pair whose member left the panel at this stage is not scored.
            surviving = None if pairs is None else [(t, e) for t, e in pairs if t in targets and e in entraps]
            estimate = estimate_panel(subset, targets, entraps, surviving, "PEP", higher_is_better=False)
            row = {
                "target": target_name,
                "donor": receipt["entrap"],
                "stage": stage,
                "T": len(targets),
                "E": len(entraps),
                "hits": estimate["N_T"],
                "false_hits": estimate["N_E"],
                "FDP": estimate["combined"],
                "yield_pct": 100 * estimate["N_T"] / max(baseline, 1),
            }
            if pairs is not None:
                row["paired_FDP"] = estimate["paired"]
            rows.append(row)
        logger.info(
            "{}: contaminant-screened target={} entrapment={}",
            target_name,
            len(contaminated_target),
            len(contaminated_entrap),
        )

    table = pd.DataFrame(rows)
    table.to_csv(out_csv, index=False)
    summary = (
        table.groupby("stage")
        .agg(FDP_mean=("FDP", "mean"), FDP_max=("FDP", "max"), yield_mean=("yield_pct", "mean"))
        .round(2)
    )
    logger.info("Pooled over {} panels:\n{}", table.target.nunique(), summary.to_string())
    logger.info(
        "FDP per panel:\n{}", table.pivot_table(index="target", columns="stage", values="FDP").round(2).to_string()
    )
    logger.info("Wrote {}", out_csv)


if __name__ == "__main__":
    app()
