"""Recreate Figure 6 tables from the recorded search results and screen measurements."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs, rna
from experiments.dark_immunopeptidome.shared.provenance import record_build

MAPPED = "Genome/transcriptome-mapped"
app = typer.Typer(add_completion=False)


def population_tables(matrix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive counts and C-terminal responses for the two disjoint peptide populations."""
    populations = {name: matrix["population"].eq(name) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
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
    return pd.DataFrame(counts), _response(matrix, by_class=False)


def _response(matrix: pd.DataFrame, *, by_class: bool) -> pd.DataFrame:
    untreated = [wells[0] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    treated = [wells[1] for wells in mpnst_dia.CELL_LINE_WELLS.values()]
    name = "class" if by_class else "residue"
    columns = {}
    for population in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL):
        frame = matrix.loc[matrix.population.eq(population)]
        residues = frame.peptide.str[-1]
        groups = residues.map(data.RESIDUE_CLASS_BY_RESIDUE) if by_class else residues
        totals = (
            pd.DataFrame(
                {name: groups, "untreated": frame[untreated].sum(axis=1), "treated": frame[treated].sum(axis=1)}
            )
            .groupby(name)[["untreated", "treated"]]
            .sum()
        )
        if by_class:
            totals = totals.reindex(data.RESIDUE_CLASSES)
        fractions = totals / totals.sum()
        ratio = fractions.treated / fractions.untreated
        if not by_class:
            ratio = ratio.where(np.isfinite(ratio) & ratio.gt(0))
        columns[population] = np.log2(ratio)
        if population == mpnst_dia.NONCANONICAL:
            sizes = totals.sum(axis=1)
    result = pd.DataFrame(columns).join(sizes.rename("detections"))
    if by_class:
        result["detections"] = result.detections.astype(int)
        return result
    return result.dropna().reset_index()


def class_response(matrix: pd.DataFrame) -> pd.DataFrame:
    """Calculate C-terminal class responses using each population's own denominator."""
    return _response(matrix, by_class=True)


def annotate_phase1(matrix: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that recover a GENCODE phase-1 ORF into that ORF's category.

    The phase-1 catalogue is a screened reference of panel b, so a peptide it explains is not
    novel; peptides the searched reference already annotated keep their category."""
    biotype = hits.drop_duplicates("peptide").set_index("peptide")["biotype"]
    category = biotype.map(mpnst_dia.PHASE1_CATEGORIES)
    if category.isna().any():
        raise ValueError(f"phase-1 biotypes without a panel category: {sorted(set(biotype[category.isna()]))}")
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    reassigned = matrix["peptide"].map(category).where(novel)
    return matrix.assign(category=reassigned.fillna(matrix["category"]))


def annotate_variants(matrix: pd.DataFrame, detected: pd.DataFrame) -> pd.DataFrame:
    """Move novel peptides that a cell line's own genomic variant explains into the variant category."""
    novel = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)
    explained = novel & matrix["peptide"].isin(set(detected["peptide"]))
    return matrix.assign(category=matrix["category"].where(~explained, mpnst_dia.VARIANT))


def annotate_genome(matrix: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Separate exact I/L genomic or transcriptomic matches without filtering detections."""
    unknown = matrix.population.eq(mpnst_dia.NONCANONICAL) & matrix.category.eq(mpnst_dia.NOVEL)
    required = set(matrix.loc[unknown, "peptide"])
    excluded = set(matrix.loc[matrix.population.eq(mpnst_dia.SOURCE_MATCH), "peptide"])
    provided = set(targets.peptide)
    if not required <= provided or provided - required - excluded:
        raise ValueError("Genome scan population differs from the source-unassigned DIA population")
    exact = set(targets.loc[targets.union_min_depth.eq(0), "peptide"])
    return matrix.assign(category=matrix.category.where(~(unknown & matrix.peptide.isin(exact)), MAPPED))


def category_counts(matrix: pd.DataFrame) -> pd.DataFrame:
    """Noncanonical peptides per ORF category, in panel order, empty categories dropped."""
    noncanonical = matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "category"]
    order = (*mpnst_dia.CATEGORY_ORDER[:-1], MAPPED, mpnst_dia.NOVEL)
    unknown = set(noncanonical) - set(order)
    if unknown:
        raise ValueError(f"categories outside the panel order: {sorted(unknown)}")
    counts = noncanonical.value_counts().reindex(order, fill_value=0)
    counts = counts[counts > 0]
    return pd.DataFrame({"category": counts.index, "count": counts.to_numpy()})


def screen_overlap(screen: pd.DataFrame, matrix: pd.DataFrame, source_exclusions: set[str]) -> pd.DataFrame:
    """Which screened peptides the re-searched noncanonical population reaches."""
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    populations = {
        name: set(matrix.loc[matrix["population"].eq(name), "peptide"])
        for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)
    }
    populations[mpnst_dia.NONCANONICAL] -= source_exclusions
    source_match = normalized.isin(source_exclusions)
    reached = {
        name: mpnst_dia.predicted_up_to_mass_equivalence(set(normalized), peptides, mpnst_dia.MAX_SUBSTITUTIONS)
        for name, peptides in populations.items()
    }
    return screen.assign(
        normalized=normalized,
        source_match=source_match,
        in_noncanonical=normalized.isin(reached[mpnst_dia.NONCANONICAL]) & ~source_match,
        in_canonical=normalized.isin(reached[mpnst_dia.CANONICAL]),
    )


def mark_phase1_orfs(screen: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    """Flag screened peptides that recover a GENCODE phase-1 ORF and name the binding peptideins."""
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    peptideins = hits[hits["annotation_decision"].eq("peptidein")]
    genes = peptideins.groupby("peptide")["gene"].agg(lambda g: "/".join(sorted(set(g))))
    label = normalized.map(genes).fillna("").where(screen["is_binder"], "")
    return screen.assign(phase1_orf=normalized.isin(set(hits["peptide"])), peptidein=label)


def reidentified_screen(overlap: pd.DataFrame) -> pd.DataFrame:
    """Restrict the screen to peptides the re-searched noncanonical population reaches, re-ranked."""
    screen = overlap[overlap["in_noncanonical"]].copy()
    screen["rank"] = screen["weighted_log2fc"].rank(ascending=False, method="first").astype(int)
    return screen.sort_values("rank", ignore_index=True)


def response_screen(screen: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Select HLA-A02:01 EL ranks below 0.5% using the exact assay sequences."""
    if set(screen.peptide) - set(predictions.peptide):
        raise ValueError("Predictions must cover every retained peptide with its exact assay spelling")
    if not predictions.allele.eq("HLA-A02:01").all():
        raise ValueError("Screen predictions must use HLA-A02:01")
    if not predictions.rank_el_percent.between(0, 100).all():
        raise ValueError("EL percentile ranks must be finite values between 0 and 100")
    joined = screen.merge(predictions, on="peptide", validate="one_to_one")
    selected = joined.loc[joined.rank_el_percent.lt(0.5)].sort_values("rank").copy()
    selected["rank"] = np.arange(1, len(selected) + 1)
    return selected


@app.command()
def main(
    binding_predictions: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = Path("results/fig6_mpnst_tables"),
    source_matches: Path = typer.Option(..., exists=True, dir_okay=False),
    source_manifest: Path = typer.Option(mpnst_dia.SOURCE_MANIFEST_PATH, exists=True, dir_okay=False),
) -> None:
    """Rebuild MS/screen tables and the header-to-gene map from recorded upstream inputs."""
    output_dir = rna._local_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "tables.log")
    logger.info("Reading screen measurements and recorded DIA results")
    source_exclusions = mpnst_dia.source_matched_sequences(source_matches, source_manifest)
    screen = data.library_screen()
    matrix = mpnst_dia.detection_matrix(source_exclusions=source_exclusions)
    counts, response = population_tables(matrix)
    class_shift = class_response(matrix)
    orfs = phase1_orfs.orf_table()
    logger.info("Matching accepted noncanonical peptides to the phase-1 ORF catalogue")
    hits = phase1_orfs.match_peptides(
        set(matrix.loc[matrix.population.eq(mpnst_dia.NONCANONICAL), "peptide"]),
        orfs,
        phase1_orfs.canonical_sequences(),
    )
    recovery = phase1_orfs.recovery_by_tier(hits, orfs)
    screen = mark_phase1_orfs(screen, hits)
    matrix = annotate_phase1(matrix, hits)
    matrix = annotate_variants(matrix, pd.read_csv(data.INPUTS_DIR / "detected_matches.csv"))
    overlap = screen_overlap(screen, matrix, source_exclusions)
    reidentified = reidentified_screen(overlap)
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
        "screen_reidentified": reidentified,
        "response_screen": response_screen(reidentified, pd.read_csv(binding_predictions)),
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    rna.extract_orf_gene_map(output_dir / "orf_gene_map.tsv", matrix, output_dir)
    inputs = [
        binding_predictions,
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
        source_matches,
        source_manifest,
        phase1_orfs.ORF_FASTA,
        *(path for well in mpnst_dia.WELLS for path in mpnst_dia.PREDICTION_DIR.glob(f"*_{well}_predictions.csv")),
    ]
    record_build(output_dir / "tables.json", inputs)
    logger.info("Saved tables and ORF-to-gene map in {}", output_dir)


if __name__ == "__main__":
    app()
