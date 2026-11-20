"""Prepare peptide provenance, own-donor coverage and donor counts for Figure 4 and S10.

The completed cascade supplies one assignment per accepted peptide. Plasma observations,
repertoire matches and numbered placements supply the donor counts and IMGT coverage.
The exported tables keep literal peptide identities and the original assignment methods.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.plasma.figures import prepare_pep_distribution, prepare_search_yield, select_cdr_example
from experiments.plasma.provenance.provenance_common import load_config

PARTIAL_ALIGNMENT_CATEGORIES = ("uniref90", "ncbi_partial_ig", "ncbi_partial_other")
INNER_ORDER = ("reference", "airr", "ncbi_ig", "ncbi_other", "no_direct")
OUTER_ORDER = (
    "reference",
    "airr",
    "ncbi_ig",
    "ncbi_other",
    "partial_alignment",
    "inferred_airr_fwr9_plus",
    "inferred_airr_fwr8",
    "inferred_airr_fwr7",
    "inferred_airr_fwr6",
    "inferred_airr_fwr5",
    "unassigned",
)


@dataclass
class FrameworkCounts:
    """Framework support by peptide and distinct peptide counts by framework sequence."""

    categories: dict[str, str]
    support_distribution: pd.DataFrame
    framework_sequences: pd.DataFrame
    peptide_framework_copies: pd.DataFrame
    associations: pd.DataFrame


def main(
    config_path: Path = typer.Option(Path("experiments/plasma/analysis.yaml"), exists=True, dir_okay=False),
) -> None:
    """Prepare scientific tables from the configured plasma search and repertoire matches."""
    run(load_config(config_path))


def figure_inputs(config: dict) -> None:
    """Prepare search yields, accepted PEP distributions and the selected CDR alignment."""
    prepare_search_yield.run(config)
    prepare_pep_distribution.run(config)
    select_cdr_example.run(config)


def run(config: dict) -> None:
    """Prepare the provenance, count and coverage tables consumed by the manuscript figures."""
    settings = config["figure4"]
    output_dir = Path(settings["output_dir"])
    if output_dir.exists():
        raise typer.BadParameter("Figure output directory must not already exist", param_hint="--output-dir")
    output_dir.mkdir(parents=True)
    configure_logging(output_dir / "figure.log")
    cascade_dir = Path(settings["cascade_dir"])
    assignments = pd.read_csv(
        cascade_dir / "peptide_provenance.tsv", sep="\t", usecols=["peptide", "provenance"], keep_default_na=False
    )
    support_analysis = _inferred_support_analysis(cascade_dir)
    annotations = _assign_display_categories(assignments, support_analysis.categories)
    counts = _ring_counts(annotations)
    annotations.to_csv(output_dir / "peptide_evidence.tsv", sep="\t", index=False)
    counts.to_csv(output_dir / "ring_counts.tsv", sep="\t", index=False)
    supplement = output_dir / "supplementary"
    supplement.mkdir(exist_ok=True)
    _write_framework_tables(supplement, support_analysis)
    matching = Path(settings["ig_input_dir"])
    observations = pd.read_csv(matching / "observations.tsv", sep="\t", usecols=["plasma_donor", "peptide"])
    support = pd.read_csv(matching / "airr_support.tsv", sep="\t", usecols=["airr_donor", "peptide", "evidence"])
    imgt_placements = Path(settings["imgt_placements"])
    assignments_path = Path(settings["peptide_search_assignments"])
    assignments = pd.read_csv(
        assignments_path,
        sep="\t",
        usecols=["peptide", "alpha_novo_only"],
        dtype={"peptide": str, "alpha_novo_only": bool},
        keep_default_na=False,
    )
    population = _donor_peptide_population(observations, support, annotations, assignments)
    _write_donor_counts(population, output_dir)
    own_matches = population.loc[population.own_repertoire, ["peptide", "plasma_donor"]]
    _, coverage = _own_airr_coverage(own_matches, pd.read_csv(imgt_placements, sep="\t", keep_default_na=False))
    coverage.to_csv(output_dir / "own_airr_imgt_coverage.tsv", sep="\t", index=False)
    logger.info("Prepared figure data for {} peptides in {}", len(annotations), output_dir)


def _write_framework_tables(supplement: Path, analysis: FrameworkCounts) -> None:
    tables = {
        "inferred_framework_support_distribution.tsv": analysis.support_distribution,
        "inferred_framework_sequence_distribution.tsv": analysis.framework_sequences,
        "inferred_peptide_framework_copy_counts.tsv": analysis.peptide_framework_copies,
        "peptide_framework_associations.tsv": analysis.associations,
    }
    for name, table in tables.items():
        table.to_csv(supplement / name, sep="\t", index=False)


def _support_display_category(support: int) -> str:
    if support <= 8:
        return f"inferred_airr_fwr{support}"
    return "inferred_airr_fwr9_plus"


def _inferred_support_analysis(cascade_dir: Path) -> FrameworkCounts:
    directory = cascade_dir / "inferred_airr"
    matches_path = (directory / "03_inferred_airr_framework_matches.tsv").resolve()
    maxima, counts = [], []
    record_keys = ["framework_source", "locus", "framework_region", "framework_sequence"]
    association_keys = ["peptide", *record_keys]
    columns = [
        "peptide",
        "total_non_bagged_support",
        "framework_source",
        "locus",
        "left_framework_region",
        "left_sequence_aa",
        "right_framework_region",
        "right_sequence_aa",
        "left_overlap_length",
        "right_overlap_length",
    ]
    for chunk in pd.read_csv(matches_path, sep="\t", usecols=columns, chunksize=100_000, keep_default_na=False):
        maxima.append(chunk.groupby("peptide").total_non_bagged_support.max())
        for side in ("left", "right"):
            region = f"{side}_framework_region"
            sequence = f"{side}_sequence_aa"
            rows = chunk.loc[
                chunk[f"{side}_overlap_length"].gt(0), ["peptide", "framework_source", "locus", region, sequence]
            ]
            rows = rows.rename(columns={region: "framework_region", sequence: "framework_sequence"})
            rows["framework_region"] = rows.framework_region.str.replace("FWR", "FR")
            counts.append(rows.groupby(association_keys).size())
    maximum = pd.concat(maxima).groupby(level=0).max().to_dict()
    support_counts = Counter(maximum.values())
    categories = {peptide: _support_display_category(support) for peptide, support in maximum.items()}
    support_distribution = pd.DataFrame(
        [
            {
                "framework_support": support,
                "peptides": support_counts[support],
                "percent_inferred_ig": 100 * support_counts[support] / len(maximum),
                "display_category": _support_display_category(support),
            }
            for support in sorted(support_counts)
        ]
    )
    associations = pd.concat(counts).groupby(level=association_keys).sum().rename("match_groups").reset_index()
    if set(associations.peptide) != set(maximum):
        raise ValueError("Every inferred peptide must retain at least one framework copy record")
    support = associations.peptide.map(maximum)
    tiers = {
        **{f"fwr{level}_peptides": support.eq(level) for level in range(5, 9)},
        "fwr9_plus_peptides": support.ge(9),
    }
    records = associations.assign(**tiers).groupby(record_keys, as_index=False)
    framework_sequences = records.agg(
        distinct_peptides=("peptide", "size"),
        **{key: (key, "sum") for key in tiers},
        match_groups=("match_groups", "sum"),
    ).sort_values(["distinct_peptides", "match_groups", *record_keys], ascending=[False, False, True, True, True, True])
    record_counts = {
        **{f"{source}_copy_records": associations.framework_source.eq(source) for source in ("airr", "ncbi")},
        **{f"fwr{level}_copy_records": associations.framework_region.eq(f"FR{level}") for level in range(1, 5)},
    }
    peptides = associations.assign(
        framework_support=support, support_tier=associations.peptide.map(categories), **record_counts
    )
    peptide_framework_copies = (
        peptides.groupby("peptide", as_index=False)
        .agg(
            framework_support=("framework_support", "first"),
            support_tier=("support_tier", "first"),
            distinct_framework_copy_records=("peptide", "size"),
            distinct_literal_framework_sequences=("framework_sequence", "nunique"),
            **{key: (key, "sum") for key in record_counts},
        )
        .sort_values(["distinct_framework_copy_records", "peptide"], ascending=[False, True])
    )
    return FrameworkCounts(
        categories=categories,
        support_distribution=support_distribution,
        framework_sequences=framework_sequences,
        peptide_framework_copies=peptide_framework_copies,
        associations=associations[association_keys],
    )


def _assign_display_categories(annotations: pd.DataFrame, support_categories: dict[str, str]) -> pd.DataFrame:
    inferred = set(annotations.loc[annotations.provenance.eq("inferred_airr"), "peptide"])
    if set(support_categories) != inferred:
        raise ValueError("Inferred IG support categories do not partition the inferred population")
    display_provenance = annotations.provenance.replace({"canonical": "reference", "reference_compatible": "reference"})
    annotations["inner_category"] = display_provenance.where(
        display_provenance.isin(("reference", "ncbi_ig", "ncbi_other", "airr")),
        "no_direct",
    )
    annotations["outer_category"] = display_provenance.replace(
        dict.fromkeys(PARTIAL_ALIGNMENT_CATEGORIES, "partial_alignment")
    )
    inferred_rows = annotations.provenance.eq("inferred_airr")
    annotations.loc[inferred_rows, "outer_category"] = annotations.loc[inferred_rows, "peptide"].map(support_categories)
    return annotations


def _donor_peptide_population(
    observations: pd.DataFrame, support: pd.DataFrame, annotations: pd.DataFrame, assignments: pd.DataFrame
) -> pd.DataFrame:
    donor_keys = ["peptide", "plasma_donor"]
    population = observations[donor_keys].copy()
    if set(population.peptide) != set(annotations.peptide):
        raise ValueError("Plasma observations and provenance must cover the same accepted peptides")
    population["private"] = population.groupby("peptide").plasma_donor.transform("size").eq(1)
    population = population.merge(annotations[["peptide", "provenance"]], on="peptide", validate="many_to_one")
    population = population.merge(assignments, on="peptide", how="left", validate="many_to_one")
    if population.alpha_novo_only.isna().any():
        raise ValueError("Plasma observations lack accepted extended-search assignments")

    direct = population.peptide.isin(support.loc[support.evidence.eq("direct"), "peptide"])
    population["ig"] = population.alpha_novo_only & (direct | population.provenance.eq("inferred_airr"))
    repertoires = support.loc[support.evidence.isin(("direct", "relaxed")), ["peptide", "airr_donor"]].drop_duplicates()
    repertoires["airr_donor_count"] = repertoires.groupby("peptide").airr_donor.transform("size")
    population = population.merge(
        repertoires.rename(columns={"airr_donor": "plasma_donor"}), on=donor_keys, how="left", validate="one_to_one"
    )
    population["own_repertoire"] = population.airr_donor_count.notna()
    population["private_reference_or_shared"] = population.private & ~population.alpha_novo_only
    population["public_ig"] = ~population.private & population.ig
    population["private_ig"] = population.private & population.ig
    population["inferred_private"] = population.private & population.provenance.eq("inferred_airr")
    population["private_ig_own"] = population.private_ig & population.own_repertoire
    population["private_ig_own_only"] = population.private_ig & population.airr_donor_count.eq(1)
    return population


def _write_donor_counts(population: pd.DataFrame, directory: Path) -> None:
    counts = population.groupby(["plasma_donor"], as_index=False).agg(
        all_private_peptides=("private", "sum"),
        private_reference_or_shared_peptides=("private_reference_or_shared", "sum"),
        private_peptides=("private_ig", "sum"),
        private_unique_airr_peptides=("private_ig_own_only", "sum"),
        inferred_private_peptides=("inferred_private", "sum"),
        public_peptides=("public_ig", "sum"),
        private_airr_peptides=("private_ig_own", "sum"),
    )
    counts.sort_values("plasma_donor", key=lambda donors: donors.str.removeprefix("Ind").astype(int)).to_csv(
        directory / "supplementary" / "ig_private_peptides.tsv", sep="\t", index=False
    )


def _ring_counts(annotations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(annotations)
    for ring, order in (("inner", INNER_ORDER), ("outer", OUTER_ORDER)):
        counts = annotations[f"{ring}_category"].value_counts()
        for category in order:
            count = int(counts.get(category, 0))
            rows.append(
                {
                    "ring": ring,
                    "category": category,
                    "peptides": count,
                    "denominator": total,
                    "percent": 100 * count / total,
                }
            )
    return pd.DataFrame(rows)


def _own_airr_coverage(eligible: pd.DataFrame, placements: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_keys = ["peptide", "plasma_donor"]
    selected = placements.loc[placements.view.eq("direct")].merge(eligible, on=pair_keys, validate="many_to_one")
    selected = selected.loc[selected.display_positions.fillna("").ne("")].copy()
    selected["display_position"] = selected.display_positions.str.split(";")
    bins = selected.explode("display_position")
    bins["display_position"] = bins.display_position.astype(int)
    if not bins.display_position.between(1, 128).all():
        raise ValueError("Schematic IMGT positions must be within 1-128")
    bins = bins.drop_duplicates([*pair_keys, "locus", "display_position"])
    mapped = selected[pair_keys].drop_duplicates().assign(placed=True)
    eligible = eligible.merge(mapped, on=pair_keys, how="left", validate="one_to_one")
    eligible["placed"] = eligible.placed.notna()
    coverage = bins.groupby(["locus", "display_position"]).size()
    return eligible, coverage.rename("donor_peptide_pairs").reset_index()


if __name__ == "__main__":
    typer.run(main)
