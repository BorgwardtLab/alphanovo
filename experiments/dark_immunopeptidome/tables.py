"""Figure 6 tables from the MPNST DIA search, source attribution and the presentation screen.

The DIA detections are split into canonical and noncanonical peptides. Noncanonical peptides
matching bovine, construct or reagent-bacterial proteins move to the source-match population.
Unassigned noncanonical peptides are then attributed, in order, to GENCODE phase-1 ORFs, to
single variants of the cell lines that detected them, and to an exact genome or transcriptome
frame. The presentation screen is compared with the remaining noncanonical population.
"""

import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, build_swap_table, variant_map
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data, mpnst_dia, phase1_orfs, rna, source_screen, variant_proteome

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
    columns, totals = {}, {}
    for population in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL):
        frame = matrix.loc[matrix["population"].eq(population)]
        residues = frame["peptide"].str[-1]
        groups = residues.map(data.RESIDUE_CLASS_BY_RESIDUE) if by_class else residues
        counts = (
            pd.DataFrame(
                {name: groups, "untreated": frame[untreated].sum(axis=1), "treated": frame[treated].sum(axis=1)}
            )
            .groupby(name)[["untreated", "treated"]]
            .sum()
        )
        totals[population] = counts.reindex(data.RESIDUE_CLASSES) if by_class else counts
        fractions = totals[population] / totals[population].sum()
        ratio = fractions["treated"] / fractions["untreated"]
        if not by_class:
            ratio = ratio.where(np.isfinite(ratio) & ratio.gt(0))
        columns[population] = np.log2(ratio)
    sizes = totals[mpnst_dia.NONCANONICAL].sum(axis=1)
    result = pd.DataFrame(columns).join(sizes.rename("detections"))
    if by_class:
        result["detections"] = result.detections.astype(int)
        return result
    return result.dropna().reset_index()


def class_response(matrix: pd.DataFrame, cell_line_wells: dict) -> pd.DataFrame:
    """Calculate C-terminal class responses using each population's own denominator."""
    return _response(matrix, cell_line_wells, by_class=True)


def unassigned(matrix: pd.DataFrame) -> pd.Series:
    """Noncanonical peptides that no source has explained yet."""
    return matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL)


def assign_sources(matrix: pd.DataFrame, categories: dict[str, str]) -> pd.DataFrame:
    """Give each unassigned noncanonical peptide the source category it maps to.

    Peptides that the searched reference or an earlier source already explained keep their
    category, so each source only claims what the previous ones left unassigned.
    """
    reassigned = matrix["peptide"].map(categories).where(unassigned(matrix))
    return matrix.assign(category=reassigned.fillna(matrix["category"]))


def phase1_categories(hits: pd.DataFrame) -> dict[str, str]:
    """Panel category of the GENCODE phase-1 ORF each matched peptide recovers."""
    biotype = hits.drop_duplicates("peptide").set_index("peptide")["biotype"]
    category = biotype.map(mpnst_dia.PHASE1_CATEGORIES)
    if category.isna().any():
        raise ValueError(f"phase-1 biotypes without a panel category: {sorted(set(biotype[category.isna()]))}")
    return category.to_dict()


def category_counts(matrix: pd.DataFrame) -> pd.DataFrame:
    """Noncanonical peptides per ORF category, in panel order, empty categories dropped."""
    noncanonical = matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "category"]
    unknown = set(noncanonical) - set(mpnst_dia.CATEGORY_ORDER)
    if unknown:
        raise ValueError(f"categories outside the panel order: {sorted(unknown)}")
    counts = noncanonical.value_counts().reindex(mpnst_dia.CATEGORY_ORDER, fill_value=0)
    counts = counts[counts > 0]
    return pd.DataFrame({"category": counts.index, "count": counts.to_numpy()})


def screen_overlap(
    screen: pd.DataFrame,
    matrix: pd.DataFrame,
    source_exclusions: set[str],
    max_substitutions: int,
    *,
    carbamidomethyl_amines: bool,
) -> pd.DataFrame:
    """Which screened peptides the re-searched noncanonical population reaches."""
    normalized = screen["peptide"].map(normalize_peptide_sequence)
    populations = {
        name: set(matrix.loc[matrix["population"].eq(name), "peptide"])
        for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)
    }
    source_match = normalized.isin(source_exclusions)
    options = MassEquivalentSearchOptions(
        max_substitutions=max_substitutions, include_exact=True, carbamidomethyl_amines=carbamidomethyl_amines
    )
    reached = {
        name: set(normalized) & variant_map(list(peptides), build_swap_table(), None, options).keys()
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


def join_binding_predictions(screen: pd.DataFrame, predictions: pd.DataFrame, allele: str) -> pd.DataFrame:
    """Join the ``allele`` EL predictions to the screen by the exact assay sequences."""
    missing = set(screen["peptide"]) - set(predictions["peptide"])
    if missing:
        raise ValueError(f"Predictions missing exact assay spellings: {sorted(missing)}")
    if not predictions["allele"].eq(allele).all():
        raise ValueError(f"Screen predictions must use {allele}")
    if not predictions["rank_el_percent"].between(0, 100).all():
        raise ValueError("EL percentile ranks must be finite values between 0 and 100")
    return screen.merge(predictions, on="peptide", validate="one_to_one")


def response_screen(screen: pd.DataFrame, predictions: pd.DataFrame, allele: str, rank_max: float) -> pd.DataFrame:
    """Select the ``allele`` EL ranks below ``rank_max`` percent using the exact assay sequences."""
    joined = join_binding_predictions(screen, predictions, allele)
    selected = joined.loc[joined["rank_el_percent"].lt(rank_max)].sort_values("rank").copy()
    selected["rank"] = np.arange(1, len(selected) + 1)
    return selected


def control_summary(targets: int, mapped: set[str], hits: pd.DataFrame) -> pd.DataFrame:
    """Observed genome or transcriptome matches against the shuffled-control distribution.

    The empirical p value counts control replicates reaching the observed match count, with the
    observation itself added to numerator and denominator, so it is never reported as zero.
    """
    totals = hits.groupby("replicate").hits.sum()
    observed = len(mapped)
    reaching = int((totals >= observed).sum())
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
                "replicates_ge_observed": reaching,
                "empirical_p": (reaching + 1) / (len(totals) + 1),
            }
        ]
    )


def line_detections(matrix: pd.DataFrame, cell_line_wells: dict) -> pd.DataFrame:
    """Unassigned noncanonical peptides and, per cell line, whether either of its wells detected them."""
    peptides = matrix.loc[unassigned(matrix)]
    lines = {line: peptides[list(wells)].any(axis=1) for line, wells in cell_line_wells.items()}
    return pd.DataFrame({"peptide": peptides["peptide"], **lines}).reset_index(drop=True)


def recorded_spellings(peptides: set[str], manifest: dict) -> set[str]:
    """Add the sequence and predicted sequences of every appended entry that records one of ``peptides``.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.tables import recorded_spellings
    >>> manifest = {"alphanovo_nc_1": {"sequence": "YVGPTRLEL", "predicted_sequences": ["YVGPTREII"]}}
    >>> sorted(recorded_spellings({"YVGPTRIEI"}, manifest))
    ['YVGPTREII', 'YVGPTRIEI']
    """
    expanded = set(peptides)
    for entry in manifest.values():
        members = {
            normalize_peptide_sequence(sequence) for sequence in (entry["sequence"], *entry["predicted_sequences"])
        }
        if members & peptides:
            expanded |= members
    return expanded


def _source_matches(matrix: pd.DataFrame, inputs: dict, settings: dict) -> pd.DataFrame:
    sources = source_screen.read_sources(inputs["source_fastas"], settings["max_substitutions"])
    bacteria = source_screen.genus_proteins(
        Path(inputs["uhgp_proteins"]), Path(inputs["uhgp_metadata"]), settings["source_genera"]
    )
    sources[settings["bacterial_source"]] = (bacteria, settings["bacterial_max_substitutions"])
    noncanonical = set(matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "peptide"])
    return source_screen.source_matches(noncanonical, sources)


@app.command()
def main(
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
    predicted_error: float = typer.Option(..., help="Predicted error level of the predictions"),
) -> None:
    """Classify the DIA detections, attribute their sources and write the Figure 6 tables."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem, overrides=[f"+predicted_error={predicted_error}"])
    cfg = cast("dict", OmegaConf.to_container(figures.figure6, resolve=True))
    inputs, settings = cfg["inputs"], cfg["settings"]
    output_dir = Path(cfg["outputs"]["tables"])
    manifest = Path(inputs["manifest"])
    reference_fasta = Path(inputs["reference_fasta"])
    phase1_fasta = Path(inputs["phase1_fasta"])
    contaminant_fastas = [Path(path) for path in inputs["contaminant_fastas"]]
    variant_references = {name: Path(path) for name, path in inputs["variant_references"].items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "tables.log")
    screen = data.library_screen(
        Path(inputs["source_data"]),
        Path(inputs["contaminant_hits"]),
        Path(inputs["peptide_origins"]),
        Path(inputs["source_mapping"]),
        settings["binder_log2fc_threshold"],
    )
    matrix = mpnst_dia.detection_matrix(
        report_path=Path(inputs["report"]),
        manifest_path=manifest,
        fasta_path=reference_fasta,
        accepted_predictions=Path(inputs["accepted_predictions"]),
        contaminant_fastas=contaminant_fastas,
        settings=settings,
    )
    logger.info("Matching noncanonical peptides to bovine, construct and bacterial sources")
    sources = _source_matches(matrix, inputs, settings)
    source_peptides = recorded_spellings(set(sources["peptide"]), json.loads(manifest.read_text()))
    excluded = matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["peptide"].isin(source_peptides)
    matrix.loc[excluded, "population"] = mpnst_dia.SOURCE_MATCH
    counts, response = population_tables(matrix, settings["cell_line_wells"])
    class_shift = class_response(matrix, settings["cell_line_wells"])
    orfs = phase1_orfs.orf_table(phase1_fasta)
    reference_proteins = phase1_orfs.canonical_sequences(reference_fasta, contaminant_fastas)
    logger.info("Matching accepted noncanonical peptides to the phase-1 ORF catalogue")
    hits = phase1_orfs.match_peptides(
        set(matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "peptide"]),
        orfs,
        reference_proteins,
        settings["max_substitutions"],
        carbamidomethyl_amines=settings["extension"]["carbamidomethyl_amines"],
    )
    recovery = phase1_orfs.recovery_by_tier(hits, orfs)
    screen = mark_phase1_orfs(screen, hits)
    matrix = assign_sources(matrix, phase1_categories(hits))
    logger.info("Matching unassigned peptides to the variant proteomes of the detecting lines")
    variants = variant_proteome.snv_matches(
        line_detections(matrix, settings["cell_line_wells"]),
        {line: {kind: Path(path) for kind, path in calls.items()} for line, calls in inputs["variant_calls"].items()},
        variant_references,
        Path(inputs["bcftools"]),
        settings["max_substitutions"],
    )
    matrix = assign_sources(matrix, dict.fromkeys(variants["peptide"], mpnst_dia.VARIANT))
    logger.info("Drawing reference-excluded shuffled controls for the genome and transcriptome scan")
    targets = sorted(matrix.loc[unassigned(matrix), "peptide"])
    controls = variant_proteome.shuffled_controls(targets, reference_proteins, settings, settings["control_workers"])
    logger.info("Mapping the unassigned peptides and their controls to the genome and transcriptome")
    scanned = variant_proteome.genome_matches(
        set(targets) | set(controls["query"]), variant_references["genome"], Path(inputs["transcripts"])
    )
    mapped = scanned & set(targets)
    hits_per_replicate = variant_proteome.control_hits(controls, scanned)
    matrix = assign_sources(matrix, dict.fromkeys(mapped, mpnst_dia.MAPPED))
    overlap = screen_overlap(
        screen,
        matrix,
        source_peptides,
        settings["max_substitutions"],
        carbamidomethyl_amines=settings["extension"]["carbamidomethyl_amines"],
    )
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
        Path(inputs["report"]),
        Path(inputs["reference_fasta"]),
        Path(inputs["manifest"]),
        tables / "variant_matches.csv",
        Path(inputs["phase1_fasta"]),
    )


if __name__ == "__main__":
    app()
