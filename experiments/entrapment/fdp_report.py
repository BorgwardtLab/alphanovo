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
from alphanovo.entrapment.panels import MASS_EQUIV_MAX_SUBSTITUTIONS, SEARCHABLE_MAX_LENGTH
from alphanovo.utils.dia_report import read_diann_report
from alphanovo.utils.fasta_mapping import load_reference_fasta
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, find_mass_equivalent_matches
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.build import DEFAULT_CONTAMINANT_FASTAS, DEFAULT_OUTPUT_ROOT, INTACT_PANEL_PREFIX
from scripts.dia_search.peptide_inputs import FORM_COLUMNS, library_keys, report_library_keys

REFERENCE_FORM_PAIRS_NAME = "reference_form_pairs.tsv"
LIBRARY_REFERENCE_FORMS_NAME = "speclib.reference_forms.tsv"
REPORT_COLUMNS = [
    "PEP",
    "Protein.Ids",
    "Stripped.Sequence",
]
app = typer.Typer(add_completion=False)


def read_library_reference_forms(path: Path) -> pd.DataFrame:
    """Read ``speclib.reference_forms.tsv``, the reference forms in the library with ``in_digest``."""
    return pd.read_csv(
        path, sep="\t", dtype=dict.fromkeys(FORM_COLUMNS, str) | {"in_digest": bool}, keep_default_na=False
    )


def side_forms(pairs: pd.DataFrame, side: str) -> pd.DataFrame:
    return pairs[[f"{side}_{column}" for column in FORM_COLUMNS]].set_axis(FORM_COLUMNS, axis=1)


def reference_form_hits(
    accepted: pd.DataFrame, pairs: pd.DataFrame, library_forms: pd.DataFrame, min_length: int, max_length: int
) -> tuple[pd.DataFrame, set[str], set[str], list[tuple[str, str]]]:
    """Flag accepted precursors of the reference forms outside the digest and of their controls.

    A sequence can be in the reference digest unmodified and outside it in a predicted form, so
    both sides are matched by peptidoform, the sequence with its UniMod accessions by site. A form
    counts when the library holds it and no I/L spelling of it comes from the reference digestion.

    Parameters
    ----------
    accepted : pandas.DataFrame
        Accepted report rows with ``Modified.Sequence`` and ``Stripped.Sequence``.
    pairs : pandas.DataFrame
        ``reference_form_pairs.tsv`` of the preparation.
    library_forms : pandas.DataFrame
        Output of :func:`read_library_reference_forms`.
    min_length, max_length : int
        Counted peptide-length range.

    Returns
    -------
    tuple
        Hits with ``peptide``, ``is_novel`` (target form) and ``is_entrap`` (control form), then the
        counted target and control sequences and their pairs, I/L-normalized.
    """
    target_keys = library_keys(side_forms(pairs, "target"))
    control_keys = library_keys(side_forms(pairs, "control"))
    normalized = library_forms.assign(sequence=library_forms["sequence"].map(normalize_peptide_sequence))
    in_digest = normalized["in_digest"].groupby(library_keys(normalized)).any()
    counted = target_keys.map(in_digest).eq(other=False) & pairs["target_sequence"].str.len().between(
        min_length, max_length
    )
    keys = report_library_keys(accepted["Modified.Sequence"]).str.split("|", n=1)
    keys = keys.str[0].map(normalize_peptide_sequence) + "|" + keys.str[1]
    hits = accepted.assign(
        is_novel=keys.isin(set(target_keys[counted])),
        is_entrap=keys.isin(set(control_keys[counted])),
        peptide=accepted["Stripped.Sequence"].map(normalize_peptide_sequence),
    )
    selected = pairs.loc[counted]
    return (
        hits.loc[hits["is_novel"] | hits["is_entrap"]],
        set(selected["target_sequence"]),
        set(selected["control_sequence"]),
        sorted(set(zip(selected["target_sequence"], selected["control_sequence"], strict=True))),
    )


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


@app.command("reference-forms")
def reference_forms(  # noqa: PLR0913
    panel_root: Path = typer.Option(..., help="Root holding each target's intact panels."),
    out_csv: Path = typer.Option(..., help="Destination for the per-panel rows."),
    panel_glob: str = typer.Option(
        f"{INTACT_PANEL_PREFIX}_shuffled", help="Shuffled panel directory pattern under each target."
    ),
    min_length: int = typer.Option(9),
    max_length: int = typer.Option(SEARCHABLE_MAX_LENGTH),
    q_value: float = typer.Option(0.01),
    pep: float = typer.Option(0.01, help="Accept-list posterior error probability ceiling."),
) -> None:
    """Report the FDP of the reference forms outside the tryptic digest from their shuffled controls.

    Rows are matched by peptidoform as in :func:`reference_form_hits`, at the run q-value cutoff
    without and with the PEP accept-list.
    """
    rows = []
    for receipt, report_path in _panels(panel_root, panel_glob):
        panel = report_path.parent.parent
        pairs = pd.read_csv(panel / REFERENCE_FORM_PAIRS_NAME, sep="\t", dtype=str, keep_default_na=False)
        library_forms = read_library_reference_forms(panel / LIBRARY_REFERENCE_FORMS_NAME)
        frame = pd.read_parquet(report_path, columns=["Q.Value", "PEP", "Stripped.Sequence", "Modified.Sequence"])
        frame = frame[frame["Q.Value"] <= q_value]
        for evidence_filter, accepted in (("none", frame), ("accept_list", frame[frame["PEP"] <= pep])):
            hits, targets, controls, panel_pairs_ = reference_form_hits(
                accepted, pairs, library_forms, min_length, max_length
            )
            rows.append(
                {
                    "target": receipt["target"],
                    "evidence_filter": evidence_filter,
                    "q_value_max": q_value,
                    "pep_value_max": pep if evidence_filter == "accept_list" else None,
                    **estimate_panel(hits, targets, controls, panel_pairs_, "PEP", higher_is_better=False),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out_csv, index=False)
    logger.info("Wrote {}\n{}", out_csv, table.to_string(index=False))


if __name__ == "__main__":
    app()
