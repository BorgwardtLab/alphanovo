"""Score the false discovery proportion of the JBMR entrapment panels.

``stack`` reports FDP at each stage of the filter cascade: the panel as built,
then the contaminant screen, then the per-identification accept-list. Every
panel member reachable to the reference FASTA is attributed to it at build time,
so the FDP reported here is that of the genuinely novel remainder.

The command reads search reports under each panel's output directory and writes one CSV
of per-panel rows.
"""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.dia_report import read_diann_report
from alphanovo.utils.entrapment import classify_entrapment_proteins, combined_fdp
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, find_mass_equivalent_matches
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.jbmr_entrapment.build import DEFAULT_JBMR_ROOT, MASS_EQUIV_MAX_SUBSTITUTIONS

DATA_DIR = Path(__file__).resolve().parent / "contaminants"
DEFAULT_CONTAMINANTS = (DATA_DIR / "crap_ccp.fasta", DATA_DIR / "haogroup_universal.fasta")
REPORT_COLUMNS = [
    "PEP",
    "Ms1.Profile.Corr",
    "Protein.Ids",
    "Stripped.Sequence",
]
app = typer.Typer(add_completion=False)


def _load_contaminants(paths: tuple[Path, ...]) -> dict[str, str]:
    records: dict[str, str] = {}
    for path in paths:
        records.update({f"{path.stem}::{header}": sequence for header, sequence in parse_fasta(path).items()})
    return records


def _panels(jbmr_root: Path, panel_glob: str) -> list[tuple[dict, Path]]:
    found = []
    for receipt_path in sorted(jbmr_root.glob(f"*/{panel_glob}/entrapment_sets.json")):
        receipt = json.loads(receipt_path.read_text())
        reports = sorted(receipt_path.parent.glob("search_*_diann/report.parquet"))
        if receipt["entrap"] == "shuffled":
            continue
        if not reports:
            logger.warning("No search report yet for {}", receipt_path.parent)
            continue
        found.append((receipt, reports[0]))
    if not found:
        raise ValueError(f"No searched panels under {jbmr_root} matching {panel_glob}")
    return found


def _panel_sides(receipt: dict, min_length: int) -> tuple[set[str], set[str]]:
    target = {p for p in (normalize_peptide_sequence(x) for x in receipt["T_A"]) if len(p) >= min_length}
    entrap = {p for p in (normalize_peptide_sequence(x) for x in receipt["E_A"]) if len(p) >= min_length}
    return target, entrap


def _hits(report_path: Path, min_length: int) -> pd.DataFrame:
    frame, _ = read_diann_report(report_path, REPORT_COLUMNS, fdr_columns=("Q.Value",))
    frame = frame[frame["Stripped.Sequence"].str.len() >= min_length]
    sides = frame["Protein.Ids"].map(classify_entrapment_proteins)
    frame = frame.assign(
        entrap=[s[0] for s in sides],
        novel=[s[1] for s in sides],
        reference=[s[2] for s in sides],
        peptide=frame["Stripped.Sequence"].map(normalize_peptide_sequence),
    )
    return frame[(frame.entrap | frame.novel) & ~frame.reference]


@app.command("stack")
def stack(  # noqa: PLR0913
    jbmr_root: Path = typer.Option(DEFAULT_JBMR_ROOT),
    out_csv: Path = typer.Option(Path("fdp_stack.csv"), help="Destination for the per-panel rows."),
    panel_glob: str = typer.Option("entrapment_*", help="Panel directory pattern under each target."),
    min_length: int = typer.Option(9),
    q_value: float = typer.Option(0.01),
    pep: float = typer.Option(0.01, help="Accept-list posterior error probability ceiling."),
    ms1_corr: float = typer.Option(0.2, help="Accept-list MS1 profile correlation floor."),
    max_substitutions: int = typer.Option(
        MASS_EQUIV_MAX_SUBSTITUTIONS,
        help="Substitutions composed for the contaminant screen.",
    ),
    chunk: int = typer.Option(1200, help="Panel members expanded per search batch."),
) -> None:
    """Report FDP for the panel, the contaminant screen, and the accept-list."""
    contaminants = _load_contaminants(DEFAULT_CONTAMINANTS)
    rows = []

    for receipt, report_path in _panels(jbmr_root, panel_glob):
        target_name = receipt["target"]
        target_panel, entrap_panel = _panel_sides(receipt, min_length)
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
        accepted = frame[(frame["PEP"] <= pep) & (frame["Ms1.Profile.Corr"] >= ms1_corr)]
        baseline = len(set(frame.loc[frame.novel, "peptide"]) & target_panel)

        stages = (
            ("panel", frame, target_panel, entrap_panel),
            ("contaminants", frame, target_panel - contaminated_target, entrap_panel - contaminated_entrap),
            ("accept_list", accepted, target_panel - contaminated_target, entrap_panel - contaminated_entrap),
        )
        for stage, subset, targets, entraps in stages:
            target_hits = set(subset.loc[subset.novel, "peptide"]) & targets
            entrap_hits = set(subset.loc[subset.entrap, "peptide"]) & entraps
            rows.append(
                {
                    "target": target_name,
                    "donor": receipt["entrap"],
                    "stage": stage,
                    "T": len(targets),
                    "E": len(entraps),
                    "hits": len(target_hits),
                    "false_hits": len(entrap_hits),
                    "FDP": combined_fdp(len(target_hits), len(entrap_hits), len(entraps) / len(targets)),
                    "yield_pct": 100 * len(target_hits) / max(baseline, 1),
                }
            )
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
