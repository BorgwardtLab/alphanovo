"""Export a finite, evidence-linked food catalogue against frozen Figure 5 species counts.

The reviewed selection is data, not a taxonomy-wide food classifier. FoodOn also
contains consumers, model organisms and questionable food associations; neither
ontology membership nor membership in plants/animals is sufficient for inclusion.
Run with --verify-lca on a compute node to reconcile the completed peptide table.
"""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import typer
from lxml import etree

from experiments.metaproteomics_explorations.species_contribution import species_counts

app = typer.Typer(add_completion=False, help=__doc__)

NS = {
    "owl": "http://www.w3.org/2002/07/owl#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "obo": "http://purl.obolibrary.org/obo/",
    "oio": "http://www.geneontology.org/formats/oboInOwl#",
}
ABOUT = "{" + NS["rdf"] + "}about"
RESOURCE = "{" + NS["rdf"] + "}resource"
FOODON_SHA256 = "1e11fc50283c6498697a7aca9606c9d914f1cda71cc5510e006d949c32df7db0"
FOODON_COMMIT = "9e189e6fa6e5d9ba20dde5885f21d356eddb35ea"
COUNT_COLUMNS = ["catalogue_peptides", "appended_peptides", "total_peptides"]
OLD_TAXIDS = {4182, 3641, 3906, 3469, 3864, 4565, 9913, 4498, 3888, 9031, 9823}
REVIEW_NOTES = {
    3859: "FoodOn sweet-pea food terms conflict with its own toxicity warning for Lathyrus odoratus; excluded as uncertain, not mapped to edible pea.",
    7955: "FoodOn contains zebrafish; model-organism ontology membership alone is not food evidence in this catalogue.",
    45834: "European bittersweet is not equated with edible tomato/potato; food-source ontology membership alone is insufficient.",
    3988: "Castor-bean ontology terms do not justify treating this species as an ordinary food source; excluded as uncertain.",
    229202: "Vaccinium darrowii is not equated with cultivated blueberry species; no entry in this finite reviewed catalogue.",
    41258: "Lens nigricans is not equated with cultivated lentil (Lens culinaris).",
    3880: "Medicago truncatula model species is not classified as food from plant membership.",
    434234: "Pistacia atlantica is not equated with pistachio (Pistacia vera).",
    434235: "Pistacia integerrima is not equated with pistachio (Pistacia vera).",
    73274: "Helianthus anomalus is not equated with cultivated sunflower (Helianthus annuus).",
    72004: "Bos mutus is not equated with domestic yak; broad FoodEx2 yak label is insufficient for this conservative catalogue.",
    2249226: "Juglans microcarpa x Juglans regia is not equated with Juglans regia.",
}


def _identity(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _evidence_for(term: etree._Element, species: str, taxid: int) -> tuple[str, str]:
    """Require an exact taxid axiom or an exact scientific-name annotation."""
    if term.find("owl:deprecated", NS) is not None:
        raise ValueError("deprecated food evidence")
    target = NS["obo"] + f"NCBITaxon_{taxid}"
    for restriction in term.findall(".//owl:Restriction", NS):
        prop = restriction.find("owl:onProperty", NS)
        value = restriction.find("owl:someValuesFrom", NS)
        if prop is not None and value is not None:
            relation = prop.get(RESOURCE, "").removeprefix(NS["obo"])
            if relation in {"RO_0001000", "RO_0002162"} and value.get(RESOURCE) == target:
                return "exact_species_taxid", relation
    for child in term:
        if (
            child.tag.rsplit("}", 1)[-1] in {"hasSynonym", "hasExactSynonym", "label"}
            and (child.text or "").casefold() == species.casefold()
        ):
            return "exact_scientific_name_annotation", child.text
    raise ValueError(f"evidence does not exactly bind {taxid}: {species}")


def _reconcile_lca(path: Path, species_rows: list[dict]) -> dict:
    """Exercise the existing species_counts contract, without remapping/searching."""
    lca = pd.read_parquet(path)
    if lca["norm"].isna().any() or lca["norm"].duplicated().any():
        raise ValueError("completed LCA has missing or duplicate normalized peptides")
    if not (lca["catalogue"] | lca["appended"]).all():
        raise ValueError("unowned completed-LCA peptide")
    if "taxonomy_incomplete" in lca:
        incomplete_resolved = lca["taxonomy_incomplete"].fillna(value=False) & lca["species"].notna()
        if incomplete_resolved.any():
            raise ValueError("incomplete hit taxonomy cannot contribute resolved species")
    counts = species_counts(lca)
    observed = {
        int(row.species_taxid): (
            row.species,
            int(row.catalogue_peptides),
            int(row.appended_peptides),
            int(row.total_peptides),
        )
        for row in counts.itertuples(index=False)
    }
    expected = {
        int(row["species_taxid"]): (row["species"], *(int(row[col]) for col in COUNT_COLUMNS)) for row in species_rows
    }
    if observed != expected:
        differing = sorted(key for key in observed.keys() | expected.keys() if observed.get(key) != expected.get(key))
        raise ValueError(f"frozen species CSV does not reconcile with species_counts: {differing[:20]}")
    return {
        "status": "verified",
        "method": "species_contribution.species_counts on preserved completed-hit LCA; exact taxid/name/count equality for every species",
        "normalized_peptides": len(lca),
        "species_resolved_peptides": int(counts["total_peptides"].sum()),
        "species_rows": len(counts),
        "catalogue_only_peptides_all_resolutions": int(lca["catalogue_only"].sum()),
        "appended_peptides_all_resolutions": int(lca["appended"].sum()),
        "shared_assignment_peptides_all_resolutions": int(lca["shared_assignments"].sum()),
    }


def _catalogue_rows(
    selection: list[dict], by_taxid: dict[int, dict], classes: dict[str, etree._Element], version_iri: str
) -> list[dict]:
    """Resolve explicit selections without expanding their taxonomic scope."""
    catalogue = []
    for entry in selection:
        taxid = int(entry["species_taxid"])
        species = by_taxid[taxid]
        group = entry["food_group"]
        if group not in {"plant", "animal"} or species["domain"] != "Eukaryota":
            raise ValueError("invalid selected food group")
        if group == "plant" and species["source_group"] != "plants":
            raise ValueError("selected plant is not in the preserved plant lineage")
        if group == "animal" and species["phylum"] not in {"Chordata", "Arthropoda", "Mollusca"}:
            raise ValueError("selected animal has an unexpected lineage")
        term = classes[NS["obo"] + entry["evidence_term"]]
        match_rule, match_evidence = _evidence_for(term, species["species"], taxid)
        catalogue.append(
            {
                **entry,
                "species": species["species"],
                "match_rule": match_rule,
                "match_evidence": match_evidence,
                "evidence_label": term.findtext("rdfs:label", namespaces=NS),
                "evidence_definition": term.findtext("obo:IAO_0000115", default="", namespaces=NS),
                "evidence_url": NS["obo"] + entry["evidence_term"],
                "evidence_source": "FoodOn reviewed food-material or food-source-organism term",
                "source_version_iri": version_iri,
                "source_sha256": FOODON_SHA256,
                "scope_note": "Species-level food association only; no edible-part, product, safety, dietary-intake or species-unique-peptide inference.",
            }
        )
    return sorted(catalogue, key=lambda row: (row["food_group"], row["food_name"]))


def _inventory_rows(species_rows: list[dict], matches: dict[int, dict]) -> tuple[list[dict], list[dict]]:
    """Partition the full inventory while keeping unmatched status non-negative."""
    food_rows, inventory = [], []
    for species in species_rows:
        taxid = int(species["species_taxid"])
        match = matches.get(taxid)
        if match:
            status = "catalogue_match"
            reason = "Exact reviewed catalogue match; included without an abundance cutoff."
            food_rows.append(
                {
                    key: match[key] if key in match else species[key]
                    for key in [
                        "species_taxid",
                        "species",
                        "food_name",
                        "food_group",
                        *COUNT_COLUMNS,
                        "evidence_term",
                        "match_rule",
                    ]
                }
            )
        elif taxid == 9606:
            status, reason = (
                "excluded_human",
                "Human is outside the nonhuman plant/animal food-wheel scope; not a claim about all human-derived food products.",
            )
        elif taxid in REVIEW_NOTES:
            status, reason = "reviewed_not_in_catalogue", REVIEW_NOTES[taxid]
        elif species["domain"] != "Eukaryota":
            status, reason = "outside_two_wheel_scope", "Non-eukaryote; no food/nonfood judgment."
        elif species["source_group"] == "fungi":
            status, reason = (
                "outside_two_wheel_scope",
                "Fungi are neither plants nor animals; edible fungi and fermentation organisms are not relabelled as plants.",
            )
        else:
            status, reason = (
                "unmatched_unreviewed",
                "No exact entry in this finite catalogue; not a negative edibility or food-association determination.",
            )
        inventory.append(
            {
                **species,
                "classification_status": status,
                "classification_note": reason,
                "food_name": match["food_name"] if match else "",
                "food_group": match["food_group"] if match else "",
                "evidence_term": match["evidence_term"] if match else "",
            }
        )
    food_rows.sort(key=lambda row: (row["food_group"], -int(row["total_peptides"]), row["food_name"]))
    return food_rows, inventory


def _export(revision: Path, *, verify_lca: bool = False) -> dict:
    data = revision / "data"
    provenance = revision / "provenance"
    source_path = provenance / "foodon-v2025-02-01.owl"
    selection_path = data / "food_catalogue_selection.csv"
    species_path = revision / "previous_canonical/fig5_species_contributions.csv"
    lca_path = revision / "previous_canonical/fig5_peptide_lca.parquet"
    source_identity = _identity(source_path)
    if source_identity["sha256"] != FOODON_SHA256:
        raise ValueError("FoodOn source snapshot changed")
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True)
    xml = etree.parse(source_path, parser=parser).getroot()
    classes = {term.get(ABOUT): term for term in xml.findall("owl:Class", NS) if term.get(ABOUT)}
    version_iri = xml.find("owl:Ontology/owl:versionIRI", NS).get(RESOURCE)
    species_rows = _read_csv(species_path)
    by_taxid = {int(row["species_taxid"]): row for row in species_rows}
    if len(by_taxid) != len(species_rows):
        raise ValueError("duplicate species taxid in frozen species CSV")
    for row in species_rows:
        values = [int(row[col]) for col in COUNT_COLUMNS]
        if any(value < 0 for value in values) or values[0] + values[1] != values[2]:
            raise ValueError("species peptide partitions do not conserve counts")
    selection = _read_csv(selection_path)
    selected_taxids = [int(row["species_taxid"]) for row in selection]
    if len(set(selected_taxids)) != len(selected_taxids) or not set(selected_taxids) >= OLD_TAXIDS:
        raise ValueError("selection duplicates taxids or loses an original food highlight")
    catalogue = _catalogue_rows(selection, by_taxid, classes, version_iri)
    matches = {int(row["species_taxid"]): row for row in catalogue}
    food_rows, inventory = _inventory_rows(species_rows, matches)
    outputs = {
        "food_counts.csv": (food_rows, list(food_rows[0])),
        "food_catalogue.csv": (catalogue, list(catalogue[0])),
        "food_inventory.csv": (inventory, list(inventory[0])),
    }
    for name, (rows, columns) in outputs.items():
        _write_csv(data / name, rows, columns)
    totals = {col: sum(int(row[col]) for row in species_rows) for col in COUNT_COLUMNS}
    groups = {
        group: {
            "species": sum(row["food_group"] == group for row in food_rows),
            **{col: sum(int(row[col]) for row in food_rows if row["food_group"] == group) for col in COUNT_COLUMNS},
        }
        for group in ("plant", "animal")
    }
    food_totals = {col: sum(int(row[col]) for row in food_rows) for col in COUNT_COLUMNS}
    excluded_totals = {
        col: sum(int(row[col]) for row in inventory if row["classification_status"] != "catalogue_match")
        for col in COUNT_COLUMNS
    }
    if any(food_totals[col] + excluded_totals[col] != totals[col] for col in COUNT_COLUMNS):
        raise ValueError("inventory conservation failed")
    manifest = {
        "schema": "figure5_food_catalogue/v1",
        "catalogue_kind": "finite manually reviewed explicit FoodOn-backed species catalogue, not a universal edible-species census",
        "sources": [
            {
                "name": "FoodOn",
                "retrieved_utc_date": "2026-09-29",
                "requested_tag": "v2025-02-01",
                "resolved_commit": FOODON_COMMIT,
                "download_url": "https://raw.githubusercontent.com/FoodOntology/foodon/v2025-02-01/foodon.owl",
                "commit_bound_url": f"https://raw.githubusercontent.com/FoodOntology/foodon/{FOODON_COMMIT}/foodon.owl",
                "release_url": "https://github.com/FoodOntology/foodon/releases/tag/v2025-02-01",
                "version_iri": version_iri,
                "version_caveat": "The downloaded tag name and embedded ontology version date differ. Reproduction is bound to these exact bytes, SHA256 and commit, not inferred from the tag date.",
                "identity": source_identity,
            }
        ],
        "matching_rules": [
            "The checked-in revision selection is the finite reviewed catalogue; all its supported exact species matches are exported, with no abundance cutoff.",
            "Evidence is a reviewed FoodOn food-material or food-source-organism term with a direct RO_0001000 derives-from or RO_0002162 in-taxon restriction to the exact species taxid, or an exact scientific-name annotation (case-insensitive, otherwise unchanged).",
            "No genus/family/kingdom descendant expansion, fuzzy common-name matching, wild-relative substitution, or taxonomy-only food classification.",
            "FoodOn membership alone is not sufficient: human consumers, model organisms and conflicting/uncertain terms are not imported wholesale.",
            "Plant and animal groups are explicit selections checked against preserved lineage; fungi, microbial fermentation sources and other unmatched organisms remain in the inventory outside these two wheels.",
            "Short food names label species associations, not detected ingredients, edible tissues, intake, product identity, food safety, or species-unique peptide evidence.",
        ],
        "count_semantics": {
            "population": "Preserved completed-hit AN+ cohort-wide NCBI LCA population; one row per distinct normalized peptide; no search, remapping or accuracy re-estimation.",
            "catalogue_peptides": "Reference-only assignment: catalogue & ~appended within the accepted AN+ search.",
            "appended_peptides": "Any AlphaNovo appended assignment within the same accepted AN+ search; shared catalogue/appended peptides assigned here by precedence.",
            "total_peptides": "catalogue_peptides + appended_peptides; disjoint normalized-peptide counts, not samples, PSMs or dietary proportions.",
            "independent_baseline": "Independent AN-minus support flags are preserved unchanged in inventory and are not used to split wheels or to infer food association.",
            "resolution": "Species-resolved LCA only. Counts are descriptive support, not species-level FDR or species-unique peptide evidence.",
        },
        "coverage": {
            "all_species": len(species_rows),
            "eukaryotic_species": sum(row["domain"] == "Eukaryota" for row in species_rows),
            "catalogue_species": len(catalogue),
            "all_catalogue_entries_matched": set(selected_taxids) == set(matches),
            "original_11_retained": sorted(OLD_TAXIDS),
            "groups": groups,
            "inventory_statuses": dict(Counter(row["classification_status"] for row in inventory)),
            "species_count_totals": totals,
            "food_count_totals": food_totals,
            "outside_food_wheels_totals": excluded_totals,
            "count_conservation": "Every species row retained exactly once in inventory; food plus outside-wheel partitions equal preserved species counts for reference-only, any-AN and total.",
            "coverage_limit": "Manual finite catalogue of reviewed FoodOn terms. Unmatched means not in this catalogue, never not food. No claim to exhaustive food taxa across all cultures, novel foods, fungi or ontology contents.",
        },
        "inputs": {
            "preserved_species_counts": _identity(species_path),
            "preserved_completed_lca": _identity(lca_path),
            "reviewed_selection": _identity(selection_path),
            "preservation_record": _identity(revision / "PRESERVATION.json"),
            "producer": _identity(Path(__file__)),
            "species_count_implementation": _identity(Path(__file__).with_name("species_contribution.py")),
        },
        "lca_reconciliation": _reconcile_lca(lca_path, species_rows)
        if verify_lca
        else {
            "status": "pending_compute_node_verification",
            "command": f"python -m experiments.metaproteomics_explorations.figure_food_catalogue --revision {revision} --verify-lca",
        },
        "outputs": {name: _identity(data / name) for name in outputs},
    }
    (provenance / "FOOD_CATALOGUE.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


@app.command()
def export(
    revision: Path = typer.Option(..., exists=True, file_okay=False),
    *,
    verify_lca: bool = typer.Option(default=False),
) -> None:
    """Export the reviewed catalogue and optionally reconcile completed LCA counts.

    Parameters
    ----------
    revision : pathlib.Path
        Frozen Figure 5 revision containing previous_canonical, data and provenance.
    verify_lca : bool
        Recompute species counts from the preserved completed-hit peptide table.
    """
    manifest = _export(revision, verify_lca=verify_lca)
    print(
        json.dumps({"coverage": manifest["coverage"], "lca_reconciliation": manifest["lca_reconciliation"]}, indent=2)
    )


if __name__ == "__main__":
    app()
