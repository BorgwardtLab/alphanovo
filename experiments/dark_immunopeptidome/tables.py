"""Recreate Figure 6 tables from the recorded search results and screen measurements."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs, rna

MAPPED = "Genome/transcriptome-mapped"
app = typer.Typer(add_completion=False)


def population_tables(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive counts and C-terminal responses for the two disjoint peptide populations.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    tuple of pandas.DataFrame
        Counts per cell line and treatment, and C-terminal residue responses.
    """
    populations = {name: matrix["population"].eq(name) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    untreated_wells = [wells[0] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    treated_wells = [wells[1] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    counts = []
    for line, wells in mpnst_dia.CELL_LINE_WELLS.items():
        for condition, well in zip(("-", "+"), wells, strict=True):
            counts.append(
                {
                    "line": line,
                    "condition": condition,
                    **{name: int((matrix[well] & mask).sum()) for name, mask in populations.items()},
                }
            )
    responses = {}
    for name, mask in populations.items():
        frame = matrix.loc[mask]
        totals = (
            pd.DataFrame(
                {
                    "residue": frame["peptide"].str[-1],
                    "untreated": frame[untreated_wells].sum(axis=1),
                    "treated": frame[treated_wells].sum(axis=1),
                }
            )
            .groupby("residue")[["untreated", "treated"]]
            .sum()
        )
        fractions = totals / totals.sum()
        ratio = fractions.treated / fractions.untreated
        responses[name] = np.log2(ratio.where(np.isfinite(ratio) & ratio.gt(0)))
        if name == mpnst_dia.NONCANONICAL:
            sizes = totals.sum(axis=1)
    response = pd.DataFrame(responses).join(sizes.rename("detections")).dropna().reset_index()
    return pd.DataFrame(counts), response


def class_response(matrix: pd.DataFrame) -> pd.DataFrame:
    """Log2 change of the C-terminal residue-class fractions under interferon, per population.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        Indexed by residue class in ``data.RESIDUE_CLASSES`` order, with one log2 fold-change
        column per population and ``detections``, the noncanonical detections in the class.
    """
    untreated = [wells[0] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    treated = [wells[1] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    columns = {}
    for population in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL):
        frame = matrix[matrix["population"].eq(population)]
        totals = (
            pd.DataFrame(
                {
                    "class": frame["peptide"].str[-1].map(data.RESIDUE_CLASS_BY_RESIDUE),
                    "untreated": frame[untreated].sum(axis=1),
                    "treated": frame[treated].sum(axis=1),
                }
            )
            .groupby("class")[["untreated", "treated"]]
            .sum()
            .reindex(data.RESIDUE_CLASSES)
        )
        fractions = totals / totals.sum()
        columns[population] = np.log2(fractions["treated"] / fractions["untreated"])
        if population == mpnst_dia.NONCANONICAL:
            columns["detections"] = totals.sum(axis=1).astype(int)
    return pd.DataFrame(columns)


def annotate_phase1(matrix: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that recover a GENCODE phase-1 ORF into that ORF's category.

    The phase-1 catalogue is a screened reference of panel b, so a peptide it explains is not
    novel; peptides the searched reference already annotated keep their category.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.
    hits : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.phase1_orfs.match_peptides` with the
        ``biotype`` column of the catalogue.

    Returns
    -------
    pandas.DataFrame
        ``matrix`` with the reassigned ``category`` column.
    """
    biotype = hits.drop_duplicates("peptide").set_index("peptide")["biotype"]
    category = biotype.map(mpnst_dia.PHASE1_CATEGORIES)
    if category.isna().any():
        raise ValueError(f"phase-1 biotypes without a panel category: {sorted(set(biotype[category.isna()]))}")
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    reassigned = matrix["peptide"].map(category).where(novel)
    return matrix.assign(category=reassigned.fillna(matrix["category"]))


def annotate_variants(matrix: pd.DataFrame, detected: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that a cell line's own genomic variant explains into the variant category.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.
    detected : pandas.DataFrame
        Shared ``inputs/detected_matches.csv``: peptide/line pairs with a detection
        and a matching single genomic variant in that cell line.

    Returns
    -------
    pandas.DataFrame
        ``matrix`` with the reassigned ``category`` column.
    """
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    explained = novel & matrix["peptide"].isin(set(detected["peptide"]))
    return matrix.assign(category=matrix["category"].where(~explained, mpnst_dia.VARIANT))


def annotate_genome(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Separate exact I/L genomic or transcriptomic matches without filtering detections.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Frozen annotated DIA detections.
    targets : pandas.DataFrame
        Previously computed genome/transcriptome scan with union_min_depth.

    Returns
    -------
    pandas.DataFrame
        Identical detections, with exact genomic matches assigned their own category.
    """
    unknown = matrix.population.eq(mpnst_dia.NONCANONICAL) & matrix.category.eq(mpnst_dia.NOVEL)
    if set(matrix.loc[unknown, "peptide"]) != set(targets.peptide):
        raise ValueError("Genome scan population differs from the source-unassigned DIA population")
    exact = set(targets.loc[targets.union_min_depth.eq(0), "peptide"])
    return matrix.assign(category=matrix.category.where(~(unknown & matrix.peptide.isin(exact)), MAPPED))


def category_counts(matrix: pd.DataFrame) -> pd.DataFrame:
    """Noncanonical peptides per ORF category, in panel order, empty categories dropped.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        Columns ``category`` and ``count``.
    """
    noncanonical = matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "category"]
    order = (*mpnst_dia.CATEGORY_ORDER[:-1], MAPPED, mpnst_dia.NOVEL)
    unknown = set(noncanonical) - set(order)
    if unknown:
        raise ValueError(f"categories outside the panel order: {sorted(unknown)}")
    counts = noncanonical.value_counts().reindex(order, fill_value=0)
    counts = counts[counts > 0]
    return pd.DataFrame({"category": counts.index, "count": counts.to_numpy()})


def screen_overlap(screen: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Which screened peptides the re-searched noncanonical population reaches.

    Parameters
    ----------
    screen : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.data.library_screen`.
    matrix : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.mpnst_dia.detection_matrix`.

    Returns
    -------
    pandas.DataFrame
        The screen with ``normalized`` and the booleans ``in_noncanonical`` (exact or
        mass-equivalent within the production substitution depth) and ``in_canonical``.
    """
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    populations = {
        name: set(matrix.loc[matrix["population"].eq(name), "peptide"])
        for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)
    }
    reached = {
        name: mpnst_dia.predicted_up_to_mass_equivalence(set(normalized), peptides, mpnst_dia.MAX_SUBSTITUTIONS)
        for name, peptides in populations.items()
    }
    return screen.assign(
        normalized=normalized,
        in_noncanonical=normalized.isin(reached[mpnst_dia.NONCANONICAL]),
        in_canonical=normalized.isin(reached[mpnst_dia.CANONICAL]),
    )


def mark_phase1_orfs(screen: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Flag screened peptides that recover a GENCODE phase-1 ORF and name the binding peptideins.

    Parameters
    ----------
    screen : pandas.DataFrame
        EpiScan table with ``peptide`` and ``is_binder``.
    hits : pandas.DataFrame
        Output of :func:`experiments.dark_immunopeptidome.phase1_orfs.match_peptides` on the
        noncanonical population, I/L-normalised peptides with the ORF columns.

    Returns
    -------
    pandas.DataFrame
        ``screen`` with ``phase1_orf`` (the peptide recovers a phase-1 ORF) and ``peptidein``
        (gene of the peptidein ORF for binders, otherwise empty).
    """
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    peptideins = hits[hits["annotation_decision"].eq("peptidein")]
    genes = peptideins.groupby("peptide")["gene"].agg(lambda g: "/".join(sorted(set(g))))
    label = normalized.map(genes).fillna("").where(screen["is_binder"], "")
    return screen.assign(phase1_orf=normalized.isin(set(hits["peptide"])), peptidein=label)


def reidentified_screen(overlap: pd.DataFrame) -> pd.DataFrame:
    """Restrict the screen to peptides the re-searched noncanonical population reaches, re-ranked.

    Parameters
    ----------
    overlap : pandas.DataFrame
        Output of :func:`screen_overlap`.

    Returns
    -------
    pandas.DataFrame
        The screen rows with ``in_noncanonical`` true, ranked over themselves by weighted
        fold change; ``is_binder`` keeps the screen-wide cutoff.
    """
    screen = overlap[overlap["in_noncanonical"]].copy()
    screen["rank"] = screen["weighted_log2fc"].rank(ascending=False, method="first").astype(int)
    return screen.sort_values("rank", ignore_index=True)


@app.command()
def main(output_dir: Path = Path("results/fig6_mpnst_tables")) -> None:
    """Rebuild MS/screen tables and the header-to-gene map from recorded upstream inputs."""
    output_dir = rna._local_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "tables.log")
    logger.info("Reading screen measurements and recorded DIA results")
    screen = data.library_screen()
    matrix = mpnst_dia.detection_matrix()
    counts, response = population_tables(matrix)
    class_shift = class_response(matrix)
    orfs = phase1_orfs.orf_table()
    logger.info("Matching accepted noncanonical peptides to the phase-1 ORF catalogue")
    hits = phase1_orfs.match_peptides(
        set(matrix.loc[matrix.population.eq(mpnst_dia.NONCANONICAL), "peptide"]),
        orfs,
        phase1_orfs.canonical_index(),
    )
    recovery = phase1_orfs.recovery_by_tier(hits, orfs)
    screen = mark_phase1_orfs(screen, hits)
    matrix = annotate_phase1(matrix, hits)
    matrix = annotate_variants(matrix, pd.read_csv(data.INPUTS_DIR / "detected_matches.csv"))
    overlap = screen_overlap(screen, matrix)
    outputs = {
        "mpnst_detections": matrix,
        "cell_line_counts": counts,
        "orf_categories": category_counts(matrix),
        "c_terminal_response": response,
        "c_terminal_class_response": class_shift.reset_index(),
        "phase1_orf_hits": hits,
        "phase1_orf_recovery": recovery.reset_index(),
        "screen": screen,
        "screen_overlap": overlap,
        "screen_reidentified": reidentified_screen(overlap),
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    rna.extract_orf_gene_map(output_dir / "orf_gene_map.tsv", matrix, output_dir)
    inputs = [
        data.SOURCE_DATA_PATH,
        *(
            data.INPUTS_DIR / name
            for name in (
                "contaminant_hits.tsv",
                "hl2ad_peptide_provenance.tsv",
                "universe_mass_equivalent.tsv",
                "detected_matches.csv",
            )
        ),
        *(mpnst_dia.CONTAMINANT_DIR / name for name in mpnst_dia.CONTAMINANT_FASTAS),
        mpnst_dia.REPORT_PATH,
        mpnst_dia.MANIFEST_PATH,
        mpnst_dia.EXTENDED_FASTA_PATH,
        mpnst_dia.SOURCE_MATCHES_PATH,
        phase1_orfs.ORF_FASTA,
        *(path for well in mpnst_dia.WELLS for path in mpnst_dia.PREDICTION_DIR.glob(f"*_{well}_predictions.csv")),
    ]
    code = [Path(__file__), *(Path(module.__file__) for module in (data, mpnst_dia, phase1_orfs, rna))]
    record = {
        "command": sys.argv,
        "inputs": {str(path.resolve()): rna._digest(path) for path in sorted(set(inputs))},
        "code": {str(path.resolve()): rna._digest(path) for path in code},
        "rows": {name: len(frame) for name, frame in outputs.items()},
    }
    (output_dir / "tables.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info("Saved tables and ORF-to-gene map in {}", output_dir)


if __name__ == "__main__":
    app()
