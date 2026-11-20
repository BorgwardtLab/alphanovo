"""Prepare peptide provenance, own-donor coverage and donor counts for Figure 4 and S10.

The completed cascade supplies one assignment per accepted peptide. Plasma observations,
repertoire matches and numbered placements supply the donor counts and IMGT coverage.
The exported tables keep literal peptide identities and the original assignment methods.
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.dia_report import DIAReportPolicy

WORKFLOW_LABELS = {"uniprot": "UniProt"}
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
    config = OmegaConf.load(config_path).figure4
    output_dir = Path(config.output_dir)
    if output_dir.exists():
        raise typer.BadParameter("Figure output directory must not already exist", param_hint="--output-dir")
    output_dir.mkdir(parents=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "figure.log")
    cascade_dir = Path(config.cascade_dir)
    annotations, inputs, cascade_manifest, support_analysis = _load_annotations(cascade_dir)
    policy = DIAReportPolicy(**cascade_manifest["acceptance_policy"])
    yield_counts, yield_manifest, yield_paths = _load_search_yield(Path(config.search_yield_counts))
    inputs.update(yield_paths)
    yield_counts.to_csv(output_dir / "search_yield_counts.tsv", sep="\t", index=False)
    counts = _ring_counts(annotations)
    annotations.to_csv(output_dir / "peptide_evidence.tsv", sep="\t", index=False)
    counts.to_csv(output_dir / "ring_counts.tsv", sep="\t", index=False)
    supplement = output_dir / "supplementary"
    supplement.mkdir(exist_ok=True)
    _write_framework_tables(supplement, support_analysis)
    observations, support, ig_inputs = _load_ig_inputs(Path(config.ig_input_dir))
    inputs.update(ig_inputs)
    imgt_placements = Path(config.imgt_placements)
    inputs["imgt_placements"] = str(imgt_placements.resolve())
    assignments_path = Path(config.peptide_search_assignments)
    inputs["peptide_search_assignments"] = str(assignments_path.resolve())
    assignments = pd.read_csv(
        assignments_path, sep="\t", dtype={"peptide": str, "alpha_novo_only": bool}, keep_default_na=False
    )
    population = _donor_peptide_population(observations, support, annotations, assignments)
    _write_donor_counts(population, output_dir)
    own_matches = population.loc[population.own_repertoire, ["workflow", "peptide", "plasma_donor"]]
    eligible, coverage = _own_airr_coverage(own_matches, pd.read_csv(imgt_placements, sep="\t", keep_default_na=False))
    coverage.to_csv(output_dir / "own_airr_imgt_coverage.tsv", sep="\t", index=False)
    receipt = {
        "project": config.project,
        "cascade_dir": str(cascade_dir.resolve()),
        "acceptance_policy": policy.to_dict(),
        "assignment_order": cascade_manifest["order"],
        "canonical_categories": cascade_manifest["categories"],
        "display_category_merges": {
            "reference": ["canonical", "reference_compatible"],
            "partial_alignment": list(PARTIAL_ALIGNMENT_CATEGORIES),
        },
        "inferred_framework_support_display": {
            "definition": "Maximum non-bagged model-supported framework residues across retained inference matches.",
            "bins": {
                "inferred_airr_fwr5": "exactly 5 residues",
                "inferred_airr_fwr6": "exactly 6 residues",
                "inferred_airr_fwr7": "exactly 7 residues",
                "inferred_airr_fwr8": "exactly 8 residues",
                "inferred_airr_fwr9_plus": "at least 9 residues",
            },
            "counts": {
                row.category: int(row.peptides)
                for row in counts.loc[
                    counts.ring.eq("outer") & counts.category.str.startswith("inferred_airr_fwr")
                ].itertuples()
            },
            "support_distribution": "supplementary/inferred_framework_support_distribution.tsv",
            "framework_sequence_distribution": "supplementary/inferred_framework_sequence_distribution.tsv",
            "individual_framework_copy_definition": "Unique framework_source/locus/framework_region/framework_sequence record retained for a peptide; not a raw molecular or read count.",
            "peptide_framework_copy_counts": "supplementary/inferred_peptide_framework_copy_counts.tsv",
        },
        "ring_orientation": {"direction": "clockwise", "start_angle_degrees": 90, "first_category": "reference"},
        "inputs": list(inputs.values()),
        "own_airr": "Accepted peptide detected in a plasma donor with own-donor support under the complete projected canonical matching relation, independently of its exclusive provenance category.",
        "all_peptide_count_inputs": {
            "definition": "All accepted literal peptide/donor pairs before IG selection",
            "inputs": list(ig_inputs.values()),
        },
        "search_assignment": "Retain a peptide for IG sharing only when every accepted observation is AlphaNovo-only.",
        "supplementary_private_counts": "supplementary/ig_private_peptides.tsv",
        "search_yield": yield_manifest,
        "own_coverage": "Full-relation AIRR matches and representative numbering. Counts deduplicate donor/peptide/locus/position; multilocus pairs can contribute in separate lanes. Pairs without coordinates count toward eligibility.",
        "coordinate_status": "Canonical accepted population rematched and placed; validated sequence-identical numbering cache entries may be reused.",
        "coordinate_coverage": {
            workflow: {"eligible_pairs": len(frame), "placed_pairs": int(frame.placed.sum())}
            for workflow, frame in eligible.groupby("workflow", sort=False)
        },
        "inner": "Reference (explicit Reference/shared hits plus post-search reference-compatible peptides), Direct IG, direct NCBI IG and other sequence evidence.",
        "outer": "Only the no-direct sector is subdivided into inference, residual partial-alignment evidence and unassigned; angles use the complete accepted-peptide denominator.",
        "mmseqs": _mmseqs_description(cascade_manifest),
        "uniref_taxon_caveat": "UniRef90 contains human and non-human proteins; database membership does not assign organism of origin.",
        "unassigned": "No source after all completed assignment steps within this workflow.",
        "canonical_caveat": "The displayed Reference category combines explicit accepted DIA reference/shared assignments and post-search reference compatibility. Original provenance and matching evidence remain distinct. PEP and sharing populations retain their explicit-report assignment rules; empty IDs alone do not establish reference assignment.",
        "direct_airr_caveat": "Includes exact/I-L, recorded mass-equivalent and complete projected anchor-bag evidence against both canonical AIRR sequence fields; consumes the direct-NCBI residual in the provenance cascade.",
    }
    (output_dir / "figure_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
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


def _framework_region_label(region: str) -> str:
    return "FWR" + region[2:] if region.startswith("FR") and not region.startswith("FWR") else region


def _inferred_support_analysis(cascade_dir: Path, manifest: dict, inputs: dict) -> FrameworkCounts:
    directory = cascade_dir / "inferred_airr"
    matches_path = (directory / "03_inferred_airr_framework_matches.tsv").resolve()
    inputs["framework_matches"] = str(matches_path)
    maximum: dict[str, int] = {}
    match_groups: Counter[tuple[str, str, str, str, str]] = Counter()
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
        values = chunk.groupby("peptide", sort=False)["total_non_bagged_support"].max()
        for peptide, support in values.items():
            maximum[str(peptide)] = max(maximum.get(str(peptide), 0), int(support))
        for row in chunk.itertuples(index=False):
            for overlap, region, sequence in (
                (row.left_overlap_length, row.left_framework_region, row.left_sequence_aa),
                (row.right_overlap_length, row.right_framework_region, row.right_sequence_aa),
            ):
                if overlap <= 0:
                    continue
                key = (row.peptide, row.framework_source, row.locus, _framework_region_label(region), sequence)
                match_groups[key] += 1
    minimum = int(manifest["config"]["min_total_framework_overlap"])
    if any(support < minimum for support in maximum.values()):
        raise ValueError("Inferred IG support falls below the configured threshold")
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
    record_keys = ["framework_source", "locus", "framework_region", "framework_sequence"]
    association_keys = ["peptide", *record_keys]
    associations = pd.DataFrame(
        [(*key, count) for key, count in match_groups.items()], columns=[*association_keys, "match_groups"]
    ).sort_values(association_keys)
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
        **{f"fwr{level}_copy_records": associations.framework_region.eq(f"FWR{level}") for level in range(1, 5)},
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


def _load_annotations(cascade_dir: Path) -> tuple[pd.DataFrame, dict, dict, FrameworkCounts]:
    manifest_path = (cascade_dir / "manifest.json").resolve()
    manifest = json.loads(manifest_path.read_text())
    inputs = {"cascade_manifest": str(manifest_path)}
    frames = []
    for name in ("peptide_provenance.tsv", "residual.tsv"):
        path = (cascade_dir / name).resolve()
        inputs[name] = str(path)
        frames.append(pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False))
    annotations, residual = frames
    keys = ["workflow", "peptide"]
    if annotations.empty or annotations.duplicated(keys).any():
        raise ValueError("Canonical provenance requires unique workflow-local peptides")
    if set(annotations.workflow) != set(WORKFLOW_LABELS):
        raise ValueError("Canonical provenance must contain the selected UniProt workflow only")
    categories = {
        "canonical",
        "reference_compatible",
        "ncbi_ig",
        "ncbi_other",
        "airr",
        "inferred_airr",
        "ncbi_partial_ig",
        "ncbi_partial_other",
        "uniref90",
        "unassigned",
    }
    if not set(annotations.provenance) <= categories:
        raise ValueError("Unknown canonical provenance category")
    expected = set(annotations.loc[annotations.provenance.eq("unassigned"), "peptide"])
    actual = residual.peptide
    if actual.duplicated().any() or set(actual) != expected:
        raise ValueError("Canonical residual must equal the final unassigned category")
    support_analysis = _inferred_support_analysis(cascade_dir, manifest, inputs)
    annotations = _assign_display_categories(annotations, support_analysis.categories)
    return annotations, inputs, manifest, support_analysis


def _mmseqs_description(manifest: dict) -> dict:
    config = manifest["config"]
    if config["mmseqs_query_policy"] != "complete_original_predicted_order":
        raise ValueError("Unknown completed MMseqs query policy")
    return {
        "query_policy": config["mmseqs_query_policy"],
        "queries": "Complete original AlphaNovo sequences in predicted residue order, including bag positions.",
        "acceptance": config["mmseqs_acceptance"],
    }


def _load_ig_inputs(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tables, inputs = [], {}
    for name in ("observations.tsv", "airr_support.tsv"):
        path = directory / name
        inputs[name] = str(path.resolve())
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        tables.append(frame.loc[frame.workflow.isin(WORKFLOW_LABELS)].copy())
    return tables[0], tables[1], inputs


def _donor_peptide_population(
    observations: pd.DataFrame, support: pd.DataFrame, annotations: pd.DataFrame, assignments: pd.DataFrame
) -> pd.DataFrame:
    keys = ["workflow", "peptide"]
    donor_keys = [*keys, "plasma_donor"]
    population = observations[donor_keys].copy()
    if population.isna().any().any() or population.duplicated(donor_keys).any():
        raise ValueError("Require unique plasma observation triples without missing values")
    if set(pd.MultiIndex.from_frame(population[keys])) != set(pd.MultiIndex.from_frame(annotations[keys])):
        raise ValueError("Figure 4 observations and provenance must cover exactly the same accepted peptides")
    population["private"] = population.groupby(keys).plasma_donor.transform("size").eq(1)
    population = population.merge(annotations[[*keys, "provenance"]], on=keys, validate="many_to_one")
    population = population.merge(assignments, on=keys, how="left", validate="many_to_one")
    if population.alpha_novo_only.isna().any():
        raise ValueError("Plasma observations lack accepted extended-search assignments")

    direct_peptides = support.loc[support.evidence.eq("direct"), keys].drop_duplicates()
    direct = pd.MultiIndex.from_frame(population[keys]).isin(pd.MultiIndex.from_frame(direct_peptides))
    population["ig"] = population.alpha_novo_only & (direct | population.provenance.eq("inferred_airr"))
    repertoires = support.loc[support.evidence.isin(("direct", "relaxed")), [*keys, "airr_donor"]].drop_duplicates()
    repertoires["airr_donor_count"] = repertoires.groupby(keys).airr_donor.transform("size")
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
    counts = population.groupby(["workflow", "plasma_donor"], as_index=False).agg(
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


def _load_search_yield(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    counts = pd.read_csv(path, sep="\t")
    metadata = {"counts": counts.to_dict("records"), "unit": "Distinct literal peptides"}
    return counts, metadata, {"search_yield": str(path.resolve())}


def _ring_counts(annotations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for workflow, frame in annotations.groupby("workflow", sort=False):
        total = len(frame)
        for ring, order in (("inner", INNER_ORDER), ("outer", OUTER_ORDER)):
            counts = frame[f"{ring}_category"].value_counts()
            for category in order:
                count = int(counts.get(category, 0))
                rows.append(
                    {
                        "workflow": workflow,
                        "ring": ring,
                        "category": category,
                        "peptides": count,
                        "denominator": total,
                        "percent": 100 * count / total,
                    }
                )
    return pd.DataFrame(rows)


def _own_airr_coverage(eligible: pd.DataFrame, placements: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_keys = ["workflow", "peptide", "plasma_donor"]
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
    coverage = bins.groupby(["workflow", "locus", "display_position"]).size()
    return eligible, coverage.rename("donor_peptide_pairs").reset_index()


if __name__ == "__main__":
    typer.run(main)
