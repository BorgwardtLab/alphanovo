"""Assign taxa to the peptides accepted by the pooled expanded search.

1. Accepted peptide-spectrum matches (PSMs) of ``pooled_augmented`` are read from
   the search report. Each PSM's spectrum is annotated with AlphaBase fragments;
   residues whose order no observed fragment resolves become a residue bag, for
   example ``PEP[TI]DE``.
2. Each I/L-normalized peptide is searched in the references as itself, as every
   sequence one mass-equivalent replacement away, as the carbamidomethylated
   cysteine alternatives of its modified forms and as the residue bags of its
   spectra. A bag with too few resolved residues to anchor a search is not
   searched, and its peptide's search counts as incomplete.
3. UniRef100 matches give NCBI TaxIDs; a peptide's taxon is the lowest common
   ancestor (LCA) of all of them. Matches to UHGP-90, the human proteome and the
   contaminants are recorded separately.

A peptide counts toward the reference when any of its PSMs is credited to a
reference protein, and toward AlphaNovo only otherwise. Outputs under
``taxonomy/data`` are the per-peptide table, species peptide counts and the
food-species counts drawn in Figure 5.
"""

import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import get_charged_frag_types
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import (
    CAM_MODIFICATION,
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import reference_scan
from experiments.metaproteomics_explorations.metaproteome_inputs import read_json
from experiments.metaproteomics_explorations.ncbi_taxonomy import (
    HUMAN_TAXID,
    TAXONOMY_RANKS,
    Taxonomy,
    common_ancestor,
    load_taxonomy,
)

SEARCH_NAME = "pooled_augmented"
FRAGMENT_TYPES = get_charged_frag_types(
    ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"], 2
)
REFERENCES = {
    "uniref100": "references.uniref100",
    "uhgp90": "references.microbial",
    "human": "references.human",
    "crap": "references.contaminant",
}
FOOD_COLUMNS = [
    "food_group",
    "food_name",
    "species_taxid",
    "species",
    "catalogue_peptides",
    "appended_peptides",
    "total_peptides",
]


def accepted_psms(run_root: Path) -> pd.DataFrame:
    """Read the accepted target PSMs of the pooled expanded search.

    Parameters
    ----------
    run_root : Path
        Figure 5 output root with ``reporting/summary/pooled_observations.parquet``.

    Returns
    -------
    pandas.DataFrame
        One row per accepted PSM with ``sample``, ``source`` (``catalogue`` or
        ``appended``) and the report columns that spectrum annotation needs.
    """
    psms = pd.read_parquet(
        run_root / "reporting/summary/pooled_observations.parquet",
        columns=[
            "run",
            "scan",
            "charge",
            "spectrum",
            "sequence",
            "assigned_modifications",
            "calculated_mass",
            "observed_mass",
            "precursor_mz",
            "retention",
            "appended_assignment",
        ],
        filters=[("search_name", "==", SEARCH_NAME)],
    )
    return pd.DataFrame(
        {
            "sample": psms["run"],
            "source": np.where(psms["appended_assignment"], "appended", "catalogue"),
            "spectrum": psms["spectrum"],
            "native_scan": psms["scan"],
            "charge": psms["charge"],
            "sequence": psms["sequence"],
            "norm": psms["sequence"].map(normalize_peptide_sequence),
            "_tmp_mods": psms["assigned_modifications"].fillna(""),
            "observed_neutral_mass": psms["observed_mass"],
            "calculated_neutral_mass": psms["calculated_mass"],
            "precursor_mz": psms["precursor_mz"],
            "rt": psms["retention"] / 60,
        }
    )


def _annotate_run(mzml: str, psms: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MODIFICATIONS), 0.0001, {})
    records = []
    with evidence.PreIndexedMzML(mzml, use_index=True, read_schema=False, iterative=True) as reader:
        scans = evidence.native_index(reader)
        for batch in batched(psms.to_dict("records"), batch_size, strict=False):
            translated = list(evidence.translate_batch(list(batch), translator))
            records.extend(evidence.annotate_batch(translated, reader, scans, FRAGMENT_TYPES)[0])
    logger.info("Annotated {:,} accepted PSMs of {}", len(records), Path(mzml).stem)
    return pd.DataFrame(records)


def annotate_spectra(psms: pd.DataFrame, mzml: dict[str, str], workers: int, batch_size: int) -> pd.DataFrame:
    """Add each PSM's AlphaBase modifications and its fragment-resolved residue bag.

    Parameters
    ----------
    psms : pandas.DataFrame
        Accepted PSMs from :func:`accepted_psms`.
    mzml : dict of str to str
        mzML path per acquisition.
    workers : int
        Acquisitions annotated in parallel.
    batch_size : int
        PSMs annotated together.

    Returns
    -------
    pandas.DataFrame
        PSMs with ``mods``, ``mod_sites`` and the bag ``pattern``.
    """
    groups = dict(tuple(psms.groupby("sample", sort=True)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        annotated = pool.map(
            partial(_annotate_run, batch_size=batch_size), [mzml[run] for run in groups], groups.values()
        )
        return pd.concat(list(annotated), ignore_index=True)


def residue_bag(pattern: str) -> str | None:
    """Return the canonical residue-bag query of a fragment-resolved pattern.

    Parameters
    ----------
    pattern : str
        Anchor-bag pattern of one PSM.

    Returns
    -------
    str or None
        I/L-normalized pattern with each bag's residues sorted, or None when the
        fragments resolve the full residue order.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.metaproteome_taxonomy import residue_bag
    >>> residue_bag("PEP[TL]IDEK"), residue_bag("PEPTIDEK")
    ('PEP[IT]IDEK', None)
    """
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    if all(isinstance(element, str) for element in elements):
        return None
    return "".join(
        element if isinstance(element, str) else "[" + "".join(sorted(element.elements())) + "]" for element in elements
    )


def _modified_sequence(alphabet: Alphabet, sequence: str, mods: str, mod_sites: str) -> str:
    return "".join(alphabet.apply_modifications(sequence, mods, mod_sites)) if mods else sequence


def peptide_queries(psms: pd.DataFrame) -> pd.DataFrame:
    """List the reference searches of every accepted normalized peptide.

    Parameters
    ----------
    psms : pandas.DataFrame
        Annotated PSMs with ``norm``, ``sequence``, ``mods``, ``mod_sites`` and ``bag``.

    Returns
    -------
    pandas.DataFrame
        Distinct ``norm``, ``kind`` (``sequence`` or ``bag``) and ``value`` rows.
    """
    swaps = build_swap_table()
    rows = [
        (norm, value) for norm in psms["norm"].unique() for value in [norm, *sorted(generate_variants(norm, swaps))]
    ]
    alphabet = Alphabet()
    forms = psms.loc[
        psms["mods"].str.contains(CAM_MODIFICATION, regex=False), ["norm", "sequence", "mods", "mod_sites"]
    ]
    for norm, sequence, mods, mod_sites in forms.drop_duplicates().itertuples(index=False):
        modified = _modified_sequence(alphabet, sequence, mods, mod_sites)
        rows.extend(
            (norm, normalize_peptide_sequence(value)) for value in generate_modified_mass_equivalent_variants(modified)
        )
    sequences = pd.DataFrame(rows, columns=["norm", "value"]).assign(kind="sequence")
    bags = psms.loc[psms["bag"].notna(), ["norm", "bag"]].rename(columns={"bag": "value"}).assign(kind="bag")
    return pd.concat([sequences, bags], ignore_index=True).drop_duplicates(ignore_index=True)


def prepare(run_root: Path, output: Path, workers: int, batch_size: int = 256) -> None:
    """Annotate accepted PSMs and write the peptide queries for the reference scan.

    Parameters
    ----------
    run_root : Path
        Figure 5 output root.
    output : Path
        New taxonomy directory receiving ``psms.parquet``, ``peptide_queries.parquet``
        and ``queries.parquet``.
    workers : int
        Acquisitions annotated in parallel.
    batch_size : int
        PSMs annotated together.
    """
    search = next(row for row in read_json(run_root / "PREPARED.json")["searches"] if row["name"] == SEARCH_NAME)
    mzml = {Path(path).stem: path for name, path in search["inputs"].items() if name.startswith("acquisition_")}
    psms = annotate_spectra(accepted_psms(run_root), mzml, workers, batch_size)
    psms["bag"] = psms["pattern"].map(residue_bag)
    psms["bag_searchable"] = psms["bag"].map(lambda bag: bag is None or is_searchable_pattern(bag))
    output.mkdir(parents=True)
    psms.to_parquet(output / "psms.parquet", index=False)
    links = peptide_queries(psms)
    queries = links[["kind", "value"]].drop_duplicates().sort_values(["kind", "value"], ignore_index=True)
    queries.insert(0, "query_id", np.arange(1, len(queries) + 1, dtype=np.int64))
    bags = queries["kind"].eq("bag")
    queries["searchable"] = True
    queries.loc[bags, "searchable"] = queries.loc[bags, "value"].map(is_searchable_pattern)
    queries.to_parquet(output / "queries.parquet", index=False)
    links.merge(queries, on=["kind", "value"])[["norm", "query_id"]].to_parquet(
        output / "peptide_queries.parquet", index=False
    )
    logger.info("Prepared {:,} queries for {:,} peptides", len(queries), psms["norm"].nunique())


def _read_hits(paths: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True).drop_duplicates()


def _lowest_common_ancestors(taxa: pd.DataFrame, taxonomy: Taxonomy) -> pd.DataFrame:
    """Summarize each peptide's distinct UniRef100 TaxIDs.

    The LCA of a set of root-first lineages is the common prefix of the
    lexicographically first and last of them, so each peptide needs only those two.
    """
    distinct = pd.DataFrame({"taxid": taxa["taxid"].unique()})
    lineages = [taxonomy.resolved_lineage(int(taxid)) for taxid in distinct["taxid"]]
    ordered = sorted({lineage for lineage in lineages if lineage is not None})
    position = {lineage: index for index, lineage in enumerate(ordered)}
    distinct["order"] = pd.array([position.get(lineage) for lineage in lineages], dtype="Int64")
    distinct["human_lineage"] = [lineage is not None and HUMAN_TAXID in lineage for lineage in lineages]
    summary = (
        taxa.merge(distinct, on="taxid")
        .groupby("norm")
        .agg(
            hit_count=("taxid", "size"),
            valid_count=("order", "count"),
            first=("order", "min"),
            last=("order", "max"),
            human_lineage=("human_lineage", "any"),
        )
    )
    summary["invalid_taxid_count"] = summary["hit_count"] - summary["valid_count"]
    summary["known_hit_lca"] = pd.array(
        [
            pd.NA if pd.isna(first) else common_ancestor(ordered[first], ordered[last])
            for first, last in zip(summary["first"], summary["last"], strict=True)
        ],
        dtype="Int64",
    )
    return summary[["known_hit_lca", "invalid_taxid_count", "human_lineage"]]


def _status(peptides: pd.DataFrame) -> pd.Series:
    status = np.select(
        [
            ~peptides["search_complete"] & peptides["uniref_hit"],
            ~peptides["search_complete"],
            ~peptides["taxonomy_complete"],
            peptides["uniref_hit"],
        ],
        [
            "incomplete_search_known_hits",
            "incomplete_search_no_known_hits",
            "incomplete_taxonomy",
            "complete_hit",
        ],
        "complete_no_hit",
    )
    return pd.Series(status, index=peptides.index)


def peptide_taxonomy(output: Path, hits: dict[str, list[str]], taxonomy: Taxonomy) -> pd.DataFrame:
    """Combine each peptide's reference matches into its taxonomic assignment.

    Parameters
    ----------
    output : Path
        Taxonomy directory written by :func:`prepare`.
    hits : dict of str to list of str
        Match files per reference from :func:`reference_scan.scan`.
    taxonomy : Taxonomy
        NCBI taxonomy.

    Returns
    -------
    pandas.DataFrame
        One row per normalized peptide, indexed and sorted by ``norm``. A
        peptide's search is complete when every residue bag of its spectra
        could be searched; its taxonomy is complete when every UniRef100 TaxID
        could be placed. ``all_hit_lca`` is the LCA only when both are complete.
    """
    psms = pd.read_parquet(output / "psms.parquet", columns=["norm", "source", "bag_searchable"])
    psms["catalogue"] = psms["source"].eq("catalogue")
    psms["appended"] = psms["source"].eq("appended")
    peptides = psms.groupby("norm").agg(
        catalogue=("catalogue", "any"),
        appended=("appended", "any"),
        owner_count=("source", "size"),
        search_complete=("bag_searchable", "all"),
    )
    links = pd.read_parquet(output / "peptide_queries.parquet")
    uniref = links.merge(_read_hits(hits["uniref100"]), on="query_id")
    taxa = uniref[["norm", "taxid"]].drop_duplicates()
    peptides = peptides.join(_lowest_common_ancestors(taxa, taxonomy))
    peptides["invalid_taxid_count"] = peptides["invalid_taxid_count"].fillna(0).astype("int64")
    peptides["taxonomy_complete"] = peptides["invalid_taxid_count"].eq(0)
    peptides["all_hit_lca"] = peptides["known_hit_lca"].where(
        peptides["search_complete"] & peptides["taxonomy_complete"]
    )
    lca = peptides["known_hit_lca"]
    peptides["known_hit_name"] = lca.map(taxonomy.name.get, na_action="ignore").astype("string")
    peptides["known_hit_rank"] = lca.map(taxonomy.reported_rank, na_action="ignore").astype("string")
    matched = {
        reference: set(links.merge(_read_hits(hits[reference]), on="query_id")["norm"])
        for reference in ("uhgp90", "human", "crap")
    }
    norms = peptides.index.to_series()
    peptides["uniref_hit"] = norms.isin(set(taxa["norm"]))
    peptides["uhgp90_hit"] = norms.isin(matched["uhgp90"])
    peptides["human_hit"] = (
        peptides.pop("human_lineage").eq(other=True)
        | norms.isin(matched["human"])
        | norms.isin(set(uniref.loc[uniref["human_representative"], "norm"]))
    )
    peptides["host_crap_present"] = norms.isin(matched["human"] | matched["crap"])
    peptides["status"] = _status(peptides)
    return peptides


def rank_annotations(peptides: pd.DataFrame, taxonomy: Taxonomy) -> pd.DataFrame:
    """Attach the source group and the seven rank names and TaxIDs of each complete LCA.

    Parameters
    ----------
    peptides : pandas.DataFrame
        Output of :func:`peptide_taxonomy`.
    taxonomy : Taxonomy
        NCBI taxonomy.

    Returns
    -------
    pandas.DataFrame
        ``peptides`` with ``taxid`` (0 without a complete LCA), ``source_group``
        and one name and one TaxID column per rank.
    """
    peptides = peptides.assign(taxid=peptides["all_hit_lca"].fillna(0).astype("int64"))
    rows = []
    for taxid in peptides.loc[peptides["taxid"].gt(0), "taxid"].unique():
        row = {"taxid": taxid, "source_group": taxonomy.source_group(taxid)}
        for ancestor in taxonomy.lineage(taxid):
            rank = taxonomy.rank.get(ancestor)
            if rank is not None:
                row[rank] = taxonomy.name[ancestor]
                row[f"{rank}_taxid"] = ancestor
        rows.append(row)
    columns = ["taxid", "source_group", *TAXONOMY_RANKS, *(f"{rank}_taxid" for rank in TAXONOMY_RANKS)]
    annotations = pd.DataFrame(rows, columns=columns)
    result = peptides.reset_index().merge(annotations, on="taxid", how="left", validate="m:1")
    result["source_group"] = result["source_group"].fillna("unresolved").astype("string")
    for rank in TAXONOMY_RANKS:
        result[rank] = result[rank].astype("string")
        result[f"{rank}_taxid"] = result[f"{rank}_taxid"].astype("Int64")
    return result


def figure_table(peptides: pd.DataFrame, taxonomy: Taxonomy) -> pd.DataFrame:
    """Add rank names, source flags and catalogue status for the figure.

    A peptide is outside the catalogue when it matches UniRef100 but the
    complete search found it in none of UHGP-90, the human proteome and the
    contaminants.

    Parameters
    ----------
    peptides : pandas.DataFrame
        Output of :func:`peptide_taxonomy`.
    taxonomy : Taxonomy
        NCBI taxonomy.

    Returns
    -------
    pandas.DataFrame
        One row per normalized peptide.
    """
    table = rank_annotations(peptides, taxonomy)
    table["appended_only"] = table["appended"] & ~table["catalogue"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    table["beyond_uhgp90"] = table["uniref_hit"] & table["search_complete"] & ~table["uhgp90_hit"]
    absent = table["search_complete"] & ~table["uhgp90_hit"] & ~table["host_crap_present"]
    table["outside_catalogue"] = table["uniref_hit"] & absent
    status = pd.Series("incomplete_exclusion", index=table.index, dtype="string")
    status[absent & ~table["uniref_hit"]] = "no_known_uniref_hit"
    status[table["outside_catalogue"]] = "outside_catalogue"
    status[table["uhgp90_hit"] | table["host_crap_present"]] = "catalogue_present"
    table["outside_catalogue_status"] = status
    return table


def species_contributions(table: pd.DataFrame) -> pd.DataFrame:
    """Count distinct peptides per species, by source and catalogue status.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`figure_table`.

    Returns
    -------
    pandas.DataFrame
        One row per species, most peptides first. A peptide with any
        reference-credited PSM counts as catalogue.
    """
    resolved = table.loc[table["species"].notna()]
    counts = resolved.groupby(["species_taxid", *TAXONOMY_RANKS, "source_group"], as_index=False, dropna=False).agg(
        catalogue_peptides=("catalogue", "sum"),
        appended_peptides=("appended_only", "sum"),
        shared_assignments_peptides=("shared_assignments", "sum"),
        beyond_uhgp90_peptides=("beyond_uhgp90", "sum"),
        total_peptides=("norm", "size"),
        outside_catalogue_peptides=("outside_catalogue", "sum"),
    )
    return counts.sort_values("total_peptides", ascending=False, kind="stable", ignore_index=True)


def food_counts(species: pd.DataFrame, food_catalogue: Path) -> tuple[pd.DataFrame, Path]:
    """Count peptides of the reviewed food species.

    Parameters
    ----------
    species : pandas.DataFrame
        Output of :func:`species_contributions`.
    food_catalogue : Path
        JSON record naming the reviewed ``food_catalogue.csv``.

    Returns
    -------
    tuple[pandas.DataFrame, Path]
        Food-species peptide counts, zero for species without peptides, and the
        reviewed catalogue file.
    """
    catalogue = Path(read_json(food_catalogue)["outputs"]["food_catalogue.csv"])
    foods = pd.read_csv(catalogue)[["food_group", "food_name", "species_taxid", "species"]]
    counted = ["catalogue_peptides", "appended_peptides", "total_peptides"]
    counts = foods.merge(species[["species_taxid", *counted]], on="species_taxid", how="left", validate="1:1")
    counts[counted] = counts[counted].fillna(0).astype("int64")
    return counts[FOOD_COLUMNS], catalogue


def mapping_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count peptides with a reference match, a complete search without one, or an incomplete search.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`figure_table`.

    Returns
    -------
    pandas.DataFrame
        Distinct-peptide counts for any reference and for UniRef100.
    """
    complete = table["search_complete"]
    records = []
    for definition, present in (
        ("any_reference", table["uniref_hit"] | table["uhgp90_hit"] | table["host_crap_present"]),
        ("uniref100", table["uniref_hit"]),
    ):
        for state, selected in (
            ("mapped", present),
            ("unmapped", ~present & complete),
            ("incomplete_search", ~present & ~complete),
        ):
            records.append(
                {
                    "definition": definition,
                    "state": state,
                    "distinct_peptides": int(selected.sum()),
                    "incomplete_search_peptides": int((selected & ~complete).sum()),
                }
            )
    return pd.DataFrame(records)


def source_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Compare LCA source groups with human-first source groups.

    Peptides with any human match count as human under human-first assignment.
    Peptides without a resolved source group are split by why: no UniRef100
    hit, an LCA above every source root, or incomplete evidence.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`figure_table`.

    Returns
    -------
    pandas.DataFrame
        Assignment method, source group and distinct-peptide count.
    """
    reasons = table["status"].map(
        {
            "complete_no_hit": "no_uniref_hit",
            "complete_hit": "broad_lca",
            "incomplete_search_known_hits": "incomplete_evidence",
            "incomplete_search_no_known_hits": "incomplete_evidence",
            "incomplete_taxonomy": "incomplete_evidence",
        }
    )
    human_first = table["source_group"].mask(table["human_hit"], "human")
    counts = []
    for assignment, source_groups in (("All-hit LCA", table["source_group"]), ("Human first", human_first)):
        summary = (
            source_groups.mask(source_groups.eq("unresolved"), reasons)
            .value_counts()
            .rename_axis("source_group")
            .reset_index(name="distinct_peptides")
        )
        summary.insert(0, "assignment", assignment)
        counts.append(summary)
    return pd.concat(counts, ignore_index=True)


def run(run_root: Path, config: dict) -> None:
    """Prepare queries, scan the references and write the Figure 5 taxonomy tables.

    Parameters
    ----------
    run_root : Path
        Figure 5 output root; results go to ``run_root / "taxonomy"``.
    config : dict
        Resolved Figure 5 configuration with ``references``, ``taxonomy``,
        ``food_catalogue`` and ``resources``.
    """
    output = run_root / "taxonomy"
    workers = config["resources"]["workers"]
    prepare(run_root, output, workers)
    references = {name: config["references"][key.split(".")[1]] for name, key in REFERENCES.items()}
    hits = reference_scan.scan(output / "queries.parquet", references, output / "scan", workers)
    files = config["taxonomy"]
    taxonomy = load_taxonomy(*(Path(files[name]) for name in ("nodes", "names", "merged", "deleted")))
    table = figure_table(peptide_taxonomy(output, hits, taxonomy), taxonomy)
    data = output / "data"
    data.mkdir()
    table.to_parquet(data / "fig5_peptide_lca.parquet", index=False)
    species = species_contributions(table)
    species.to_csv(data / "fig5_species_contributions.csv", index=False)
    foods, catalogue = food_counts(species, Path(config["food_catalogue"]))
    foods.to_csv(data / "food_counts.csv", index=False)
    shutil.copyfile(catalogue, data / "food_catalogue.csv")
    logger.info("Wrote taxonomy for {:,} peptides", len(table))
