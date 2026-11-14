"""Figure 6 tables from the MPNST DIA search, source attribution and the presentation screen.

The DIA detections are split into canonical and noncanonical peptides. Noncanonical peptides
matching bovine, construct or reagent-bacterial proteins move to the source-match population.
Unassigned noncanonical peptides are then attributed, in order, to GENCODE phase-1 ORFs, to
single variants of the cell lines that detected them, and to an exact genome or transcriptome
frame. The presentation screen is compared with the remaining noncanonical population.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs, rna, source_screen, variant_proteome

MAPPED = "Genome/transcriptome-mapped"
BACTERIA = "bacteria (UHGP-100)"
app = typer.Typer(add_completion=False)


def population_tables(matrix: pd.DataFrame, cell_line_wells: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive counts and C-terminal responses for the two disjoint peptide populations."""
    populations = {name: matrix["population"].eq(name) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    counts = []
    for line, wells in cell_line_wells.items():
        for condition, well in zip(("-", "+"), wells, strict=True):
            counts.append(
                {
                    "line": line,
                    "condition": condition,
                    **{name: int((matrix[well] & mask).sum()) for name, mask in populations.items()},
                }
            )
    return pd.DataFrame(counts), _response(matrix, cell_line_wells, by_class=False)


def _response(matrix: pd.DataFrame, cell_line_wells: dict, *, by_class: bool) -> pd.DataFrame:
    untreated = [wells[0] for wells in cell_line_wells.values()]
    treated = [wells[1] for wells in cell_line_wells.values()]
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


def class_response(matrix: pd.DataFrame, cell_line_wells: dict) -> pd.DataFrame:
    """Calculate C-terminal class responses using each population's own denominator."""
    return _response(matrix, cell_line_wells, by_class=True)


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


def annotate_genome(matrix: pd.DataFrame, mapped: set[str]) -> pd.DataFrame:
    """Move unassigned noncanonical peptides encoded in the genome or a transcript into the mapped category."""
    unassigned = matrix.population.eq(mpnst_dia.NONCANONICAL) & matrix.category.eq(mpnst_dia.NOVEL)
    return matrix.assign(category=matrix.category.where(~(unassigned & matrix.peptide.isin(mapped)), MAPPED))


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


def screen_overlap(
    screen: pd.DataFrame, matrix: pd.DataFrame, source_exclusions: set[str], max_substitutions: int = 2
) -> pd.DataFrame:
    """Which screened peptides the re-searched noncanonical population reaches."""
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    populations = {
        name: set(matrix.loc[matrix["population"].eq(name), "peptide"])
        for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)
    }
    populations[mpnst_dia.NONCANONICAL] -= source_exclusions
    source_match = normalized.isin(source_exclusions)
    reached = {
        name: mpnst_dia.reached_reference_peptides(peptides, set(normalized), max_substitutions)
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


def response_screen(
    screen: pd.DataFrame, predictions: pd.DataFrame, allele: str = "HLA-A02:01", rank_max: float = 0.5
) -> pd.DataFrame:
    """Select HLA-A02:01 EL ranks below 0.5% using the exact assay sequences."""
    if set(screen.peptide) - set(predictions.peptide):
        raise ValueError(
            f"Predictions missing exact assay spellings: {sorted(set(screen.peptide) - set(predictions.peptide))}"
        )
    if not predictions.allele.eq(allele).all():
        raise ValueError(f"Screen predictions must use {allele}")
    if not predictions.rank_el_percent.between(0, 100).all():
        raise ValueError("EL percentile ranks must be finite values between 0 and 100")
    joined = screen.merge(predictions, on="peptide", validate="one_to_one")
    selected = joined.loc[joined.rank_el_percent.lt(rank_max)].sort_values("rank").copy()
    selected["rank"] = np.arange(1, len(selected) + 1)
    return selected


def control_summary(targets: int, mapped: set[str], hits: pd.DataFrame) -> pd.DataFrame:
    """Observed genome or transcriptome matches against the shuffled-control distribution.

    The empirical p value counts control replicates reaching the observed match count, with the
    observation itself added to numerator and denominator, so it is never reported as zero.
    """
    totals = hits.groupby("replicate").hits.sum()
    observed = len(mapped)
    return pd.DataFrame(
        [
            {
                "targets": targets,
                "observed_matches": observed,
                "observed_rate": observed / targets,
                "replicates": len(totals),
                "control_mean": totals.mean(),
                "control_q025": totals.quantile(0.025),
                "control_q975": totals.quantile(0.975),
                "control_max": totals.max(),
                "replicates_ge_observed": int((totals >= observed).sum()),
                "empirical_p": (int((totals >= observed).sum()) + 1) / (len(totals) + 1),
            }
        ]
    )


def line_detections(matrix: pd.DataFrame, cell_line_wells: dict) -> pd.DataFrame:
    """Unassigned noncanonical peptides and, per cell line, whether either of its wells detected them."""
    unassigned = matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)]
    lines = {line: unassigned[list(wells)].any(axis=1) for line, wells in cell_line_wells.items()}
    return pd.DataFrame({"peptide": unassigned["peptide"], **lines}).reset_index(drop=True)


def _source_matches(matrix: pd.DataFrame, inputs: dict, settings: dict) -> pd.DataFrame:
    sources = source_screen.read_sources(inputs["source_fastas"], settings["max_substitutions"])
    bacteria = source_screen.genus_proteins(inputs["uhgp_proteins"], inputs["uhgp_metadata"], settings["source_genera"])
    sources[BACTERIA] = (bacteria, settings["bacterial_max_substitutions"])
    noncanonical = set(matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "peptide"])
    return source_screen.source_matches(noncanonical, sources)


@app.command()
def main(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Classify the DIA detections, attribute their sources and write the Figure 6 tables."""
    cfg = load_config(config)["figure6"]
    inputs, settings = cfg["inputs"], cfg["settings"]
    output_dir = cfg["outputs"]["tables"]
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "tables.log")
    screen = data.library_screen(
        inputs["source_data"],
        inputs["contaminant_hits"],
        inputs["peptide_origins"],
        inputs["source_mapping"],
        settings["binder_log2fc_threshold"],
    )
    matrix = mpnst_dia.detection_matrix(
        report_path=inputs["report"],
        manifest_path=inputs["manifest"],
        fasta_path=inputs["reference_fasta"],
        accepted_predictions=inputs["accepted_predictions"],
        contaminant_fastas=inputs["contaminant_fastas"],
        settings=settings,
    )
    logger.info("Matching noncanonical peptides to bovine, construct and bacterial sources")
    sources = _source_matches(matrix, inputs, settings)
    source_peptides = set(sources["peptide"])
    excluded = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["peptide"].isin(source_peptides)
    matrix.loc[excluded, "population"] = mpnst_dia.SOURCE_MATCH
    counts, response = population_tables(matrix, settings["cell_line_wells"])
    class_shift = class_response(matrix, settings["cell_line_wells"])
    orfs = phase1_orfs.orf_table(inputs["phase1_fasta"])
    reference_proteins = phase1_orfs.canonical_sequences(inputs["reference_fasta"], inputs["contaminant_fastas"])
    logger.info("Matching accepted noncanonical peptides to the phase-1 ORF catalogue")
    hits = phase1_orfs.match_peptides(
        set(matrix.loc[matrix.population.eq(mpnst_dia.NONCANONICAL), "peptide"]),
        orfs,
        reference_proteins,
        settings["max_substitutions"],
    )
    recovery = phase1_orfs.recovery_by_tier(hits, orfs)
    screen = mark_phase1_orfs(screen, hits)
    matrix = annotate_phase1(matrix, hits)
    logger.info("Matching unassigned peptides to the variant proteomes of the detecting lines")
    variants = variant_proteome.snv_matches(
        line_detections(matrix, settings["cell_line_wells"]),
        inputs["variant_calls"],
        inputs["variant_references"],
        inputs["bcftools"],
        settings["max_substitutions"],
    )
    matrix = annotate_variants(matrix, variants)
    logger.info("Drawing reference-excluded shuffled controls for the genome and transcriptome scan")
    unassigned = matrix.population.eq(mpnst_dia.NONCANONICAL) & matrix.category.eq(mpnst_dia.NOVEL)
    targets = sorted(matrix.loc[unassigned, "peptide"])
    controls = variant_proteome.shuffled_controls(targets, reference_proteins, settings, settings["control_workers"])
    logger.info("Mapping the unassigned peptides and their controls to the genome and transcriptome")
    scanned = variant_proteome.genome_matches(
        set(targets) | set(controls["query"]), inputs["variant_references"]["genome"], inputs["transcripts"]
    )
    mapped = scanned & set(targets)
    hits_per_replicate = variant_proteome.control_hits(controls, scanned)
    matrix = annotate_genome(matrix, mapped)
    overlap = screen_overlap(screen, matrix, source_peptides, settings["max_substitutions"])
    reidentified = reidentified_screen(overlap)
    outputs = {
        "mpnst_detections": matrix,
        "source_matches": sources,
        "variant_matches": variants,
        "genome_matches": pd.DataFrame({"peptide": sorted(mapped)}),
        "genome_control_hits": hits_per_replicate,
        "genome_control_summary": control_summary(len(targets), mapped, hits_per_replicate),
        "cell_line_counts": counts,
        "orf_categories": category_counts(matrix),
        "c_terminal_response": response,
        "c_terminal_class_response": class_shift.reset_index(),
        "phase1_orf_hits": hits,
        "phase1_orf_recovery": recovery.reset_index(),
        "screen": screen,
        "screen_overlap": overlap,
        "screen_reidentified": reidentified,
        "response_screen": response_screen(
            reidentified,
            pd.read_csv(inputs["binding_predictions"]),
            settings["binding_allele"],
            settings["binding_rank_max"],
        ),
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    rna.extract_orf_gene_map(
        output_dir / "orf_gene_map.tsv", matrix, output_dir, rna_sources(inputs, output_dir), settings
    )
    logger.info("Saved tables and ORF-to-gene map in {}", output_dir)


def rna_sources(inputs: dict, tables: Path) -> rna.RNASources:
    """Search outputs and source tables the RNA comparison reads."""
    return rna.RNASources(
        inputs["report"],
        inputs["reference_fasta"],
        inputs["manifest"],
        tables / "variant_matches.csv",
        inputs["phase1_fasta"],
    )


if __name__ == "__main__":
    app()
