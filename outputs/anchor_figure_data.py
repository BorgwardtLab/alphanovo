"""Convert the completed spectrum-constrained reduction into Figure 5 data.

All validation and conversion is deliberately runtime-only; invoke on compute.
The frozen reference root and all original scientific tables remain read-only.
"""

import csv
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import typer

from experiments.metaproteomics_explorations import figure_sources, isobaric_taxonomy, species_contribution
from outputs import anchor_mapping_runner as runner
from outputs.anchor_mapping_inputs import POPULATION

app = typer.Typer(add_completion=False)
SCHEMA = "anchor_figure_data/v2"
EXPECTED_PEPTIDES = POPULATION["peptide_count"]
EXPECTED_PSMS = POPULATION["accepted_psms"]
REFERENCES = ("uniref100", "uhgp90")
BOOL_COLUMNS = (
    "catalogue",
    "appended",
    "population_coverage_complete",
    "search_complete",
    "uniref_search_complete",
    "uhgp_search_complete",
    "taxonomy_complete",
    "uhgp_present",
)
PEPTIDE_COLUMNS = (
    "norm",
    *BOOL_COLUMNS,
    "owner_count",
    "status",
    "known_hit_lca",
    "all_hit_lca",
    "invalid_taxids",
    "uhgp_presence_status",
)
OUTPUT_NAMES = (
    "fig5_peptide_lca.parquet",
    "fig5_species_contributions.csv",
    "fig5_species_contributions_by_run.csv",
    "peptides_by_run.parquet",
    "baseline_peptide_lca.parquet",
    "baseline_memberships.parquet",
    "BASELINE.json",
)


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _bound_identity(record: dict, path: Path | None = None, *, digest: bool = True) -> dict:
    if path is not None:
        _require(Path(record["path"]).resolve() == Path(path).resolve(), f"Input identity path mismatch: {path}")
    runner.check_identity(record, digest=digest)
    return record


def _validate_mapping_reference(preparation: dict, scan: dict, reduction: dict, kind: str) -> None:
    entry = scan["references"][kind]
    _require(
        entry.get("complete") is True
        and entry.get("execution_complete") is True
        and reduction["reference_search_completeness"].get(kind) is True,
        f"Reference search incomplete: {kind}",
    )
    _require(entry["identity"] == preparation["references"][kind], f"Reference binding differs: {kind}")
    shards = entry["shard_files"]
    _require(
        shards == reduction["consumed_shards"][kind] and len(shards) == scan["shards"],
        f"Not every completed shard was consumed: {kind}",
    )
    expected_paths = {
        str((Path(entry["directory"]) / f"shard_{index}.tsv").resolve()) for index in range(scan["shards"])
    }
    _require({record["path"] for record in shards} == expected_paths, f"Duplicate or missing shard: {kind}")
    for record in shards:
        # The reduction's SHA256-bound manifest certifies consumption. Check
        # frozen metadata without rereading every enormous raw hit shard.
        _bound_identity(record, digest=False)
    _bound_identity(entry["stats_identity"])
    stats = runner.read_json(entry["stats_identity"]["path"])
    _require(stats == entry["stats"], f"Reference statistics differ: {kind}")
    for key, value in {
        "reference_kind": kind,
        "size": entry["identity"]["size"],
        "query_count": preparation["searchable_patterns"],
        "threads": scan["threads"],
        "shards": scan["shards"],
        "sample_fraction": 1.0,
    }.items():
        _require(stats[key] == value, f"Reference statistics mismatch: {kind}/{key}")
    _require(
        Path(stats["path"]).resolve() == Path(entry["identity"]["path"]).resolve(),
        f"Reference statistics path mismatch: {kind}",
    )


def _validate_input_graph(preparation: dict, *, legacy_baseline: bool) -> dict:
    _bound_identity(preparation["input_manifest"])
    inputs = runner.read_json(preparation["input_manifest"]["path"])
    _require(inputs["evidence"] == preparation["population_census"], "Input manifest census differs")
    _require(inputs["references"] == preparation["references"], "Input manifest references differ")
    if legacy_baseline:
        species_contribution.validate_original_inputs(inputs)
        _require("population" not in preparation, "Baseline requires the explicit legacy AN\u2212 owner reduction")
    else:
        _require(inputs.get("schema") == "anplus_identification_inputs/v1", "Not an AN+ census manifest")
        _require(inputs.get("population") == POPULATION, "AN+ population metadata differs")
        _bound_identity(inputs["original_inputs"])
        original = runner.read_json(inputs["original_inputs"]["path"])
        species_contribution.validate_original_inputs(original)
        for key in ("searches", "references", "analysis_identity"):
            _require(inputs[key] == original[key], f"Original input graph differs: {key}")
    return inputs


def _validate_mapping(mapping: Path, *, legacy_baseline: bool = False) -> tuple[dict, dict, dict, dict, dict]:
    identities = {name: runner.identity(mapping / f"{name}.json") for name in ("preparation", "scan", "reduction")}
    preparation, scan, reduction = (runner.read_json(mapping / f"{name}.json") for name in identities)
    for name, record in (("preparation", preparation), ("scan", scan), ("reduction", reduction)):
        version = "v1" if legacy_baseline or name == "scan" else "v2"
        _require(record.get("schema") == f"anchor_mapping_{name}/{version}", f"Incompatible {name} schema")
        _require(record.get("scientific_model") == runner.MODEL, f"Incompatible {name} scientific model")
    _require(preparation.get("complete") is True, "Preparation is not complete")
    _require(
        preparation.get("population_complete") is True
        and not preparation["missing_runs"]
        and preparation["missing_population_memberships"] == 0,
        "Preparation population is incomplete",
    )
    _require(
        scan.get("complete") is True and scan.get("execution_complete") is True and scan["sample_fraction"] == 1.0,
        "Both full references must have completed scanning",
    )
    _require(reduction.get("execution_complete") is True, "Reduction did not complete")
    for record in (scan, reduction):
        _require(record["preparation_sha256"] == identities["preparation"]["sha256"], "Preparation binding differs")
    _require(reduction["scan_sha256"] == identities["scan"]["sha256"], "Reduction scan binding differs")
    _require(sum(reduction["psm_counts"].values()) == preparation["owners"], "Reduction PSM denominator differs")
    if not legacy_baseline:
        _require(preparation.get("population") == POPULATION, "Preparation is not the full AN+ cohort")
        for record in (scan, reduction):
            _require(record.get("population") == POPULATION, "Execution AN+ population metadata differs")
        _require(preparation["owners"] == EXPECTED_PSMS, "Unexpected accepted AN+ PSM population")
        _require(
            sum(reduction["peptide_counts"].values()) == EXPECTED_PEPTIDES, "Reduction peptide denominator differs"
        )
    _require(
        set(scan["references"]) == set(REFERENCES) and set(reduction["consumed_shards"]) == set(REFERENCES),
        "Missing or unexpected reference",
    )
    _require(type(scan["shards"]) is int and scan["shards"] > 0, "Invalid reference shard count")
    for kind in REFERENCES:
        _validate_mapping_reference(preparation, scan, reduction, kind)
    for record in preparation["references"].values():
        _bound_identity(record, digest=False)
    for record in preparation["auxiliary_taxonomy"].values():
        _bound_identity(record)
    for name, record in preparation["files"].items():
        _bound_identity(record, mapping / name if name == "mapping.sqlite" else None)
    names = ("psm_maps.tsv",) if legacy_baseline else ("peptide_maps.tsv", "psm_maps.tsv")
    for name in names:
        identities[name] = _bound_identity(reduction["files"][name], mapping / name)
    inputs = _validate_input_graph(preparation, legacy_baseline=legacy_baseline)
    return preparation, scan, reduction, inputs, identities


def _read_peptides(path: Path, reduction: dict) -> pd.DataFrame:
    # JSON-heavy raw/resolved taxa and per-run memberships are never materialized.
    table = pd.read_csv(path, sep="\t", usecols=list(PEPTIDE_COLUMNS), dtype="string", keep_default_na=False)
    _require(
        len(table) == EXPECTED_PEPTIDES and not table["norm"].duplicated().any() and table["norm"].ne("").all(),
        "Peptide table must cover each cohort norm exactly once",
    )
    for name in BOOL_COLUMNS:
        _require(table[name].isin(["True", "False"]).all(), f"Invalid boolean column: {name}")
        table[name] = table[name].eq("True").astype(bool)
    table["owner_count"] = pd.to_numeric(table["owner_count"], errors="raise").astype("int64")
    _require(
        table["owner_count"].gt(0).all() and int(table["owner_count"].sum()) == EXPECTED_PSMS,
        "Peptide owner population differs",
    )
    for name in ("known_hit_lca", "all_hit_lca"):
        table[name] = pd.to_numeric(table[name].replace("", pd.NA), errors="raise").astype("Int64")
        _require(table[name].dropna().gt(0).all(), f"Nonpositive LCA in {name}")
    invalid_counts = []
    for value in table.pop("invalid_taxids"):
        invalid = json.loads(value)
        _require(
            isinstance(invalid, list)
            and all(isinstance(item, dict) and "raw_taxid" in item and "reason" in item for item in invalid),
            "Malformed invalid TaxID evidence",
        )
        invalid_counts.append(len(invalid))
    table["invalid_taxid_count"] = invalid_counts
    table["uniref_hit"] = table["known_hit_lca"].notna() | table["invalid_taxid_count"].gt(0)
    _require(
        table["taxonomy_complete"].eq(table["invalid_taxid_count"].eq(0)).all(),
        "Taxonomy completeness differs from invalid-hit evidence",
    )
    expected_status = [
        runner.result_status(search_complete=search, taxonomy_complete=taxonomy, has_hits=hit)
        for search, taxonomy, hit in zip(
            table["search_complete"], table["taxonomy_complete"], table["uniref_hit"], strict=True
        )
    ]
    _require(table["status"].eq(expected_status).all(), "Peptide status contradicts its evidence")
    _require(table["status"].value_counts().to_dict() == reduction["peptide_counts"], "Peptide status counts differ")
    _require(
        table["search_complete"]
        .eq(table["population_coverage_complete"] & table["uniref_search_complete"] & table["uhgp_search_complete"])
        .all(),
        "Peptide search completeness is inconsistent",
    )
    _require(table["population_coverage_complete"].all(), "Completed cohort has uncovered peptide populations")
    complete = table["search_complete"] & table["taxonomy_complete"]
    expected_lca = table["known_hit_lca"].where(complete)
    _require(table["all_hit_lca"].fillna(0).eq(expected_lca.fillna(0)).all(), "All-hit LCA violates completion gate")
    expected_presence = pd.Series("unknown", index=table.index, dtype="string")
    expected_presence.loc[table["uhgp_search_complete"]] = "absent"
    expected_presence.loc[table["uhgp_present"]] = "present"
    _require(table["uhgp_presence_status"].eq(expected_presence).all(), "UHGP presence status contradicts evidence")
    table["taxonomy_incomplete"] = ~complete
    table["uhgp90_hit"] = table["uhgp_present"]
    table["taxid"] = table["all_hit_lca"].fillna(0).astype("int64")
    return table


def _catalogue(catalogue_output: Path, identities: dict, norms: pd.Series) -> tuple[pd.DataFrame, dict]:
    manifest_path = catalogue_output / "CATALOGUE.json"
    manifest = runner.read_json(manifest_path)
    _require(
        manifest.get("schema") == "anchor_figure_catalogue/v2"
        and manifest.get("scientific_model") == runner.MODEL
        and manifest.get("population") == POPULATION
        and manifest.get("complete") is True
        and manifest.get("execution_complete") is True,
        "Catalogue presence must have a completed compatible manifest",
    )
    for name in ("preparation", "reduction"):
        _require(manifest["inputs"][name] == identities[name], f"Catalogue {name} binding differs")
        _require(manifest[f"{name}_sha256"] == identities[name]["sha256"], f"Catalogue {name} digest differs")
    name = "peptide_catalogue_presence.parquet"
    record = _bound_identity(manifest["outputs"][name], catalogue_output / name)
    table = pd.read_parquet(catalogue_output / name)
    _require(
        list(table.columns) == ["norm", "host_crap_present", "host_crap_search_complete"],
        "Unexpected catalogue presence schema",
    )
    _require(
        table["norm"].notna().all() and not table["norm"].duplicated().any() and set(table["norm"]) == set(norms),
        "Catalogue presence peptide population differs",
    )
    for column in ("host_crap_present", "host_crap_search_complete"):
        _require(table[column].dtype == bool and table[column].notna().all(), f"Invalid catalogue column: {column}")
    return table, {"manifest": runner.identity(manifest_path), "presence": record}


def _rank_annotations(table: pd.DataFrame, preparation: dict) -> pd.DataFrame:
    references = preparation["references"]
    for name in ("nodes", "names"):
        _bound_identity(references[name])
    taxonomy = isobaric_taxonomy._load_taxonomy(Path(references["nodes"]["path"]), Path(references["names"]["path"]))
    _require(taxonomy.lineage(1) == (1,), "Taxonomy has no valid NCBI root")
    rows = []
    for raw_taxid in table.loc[table["taxid"].gt(0), "taxid"].unique():
        taxid = int(raw_taxid)
        lineage = taxonomy.lineage(taxid)
        _require(lineage is not None, f"Completed LCA has invalid ancestry: {taxid}")
        row = {"taxid": taxid, "source_group": figure_sources._source_group(taxid, taxonomy)}
        for ancestor in lineage:
            rank = taxonomy.rank.get(ancestor)
            if rank in isobaric_taxonomy.RANKS:
                row[rank] = taxonomy.name[ancestor]
                row[f"{rank}_taxid"] = ancestor
        rows.append(row)
    # Exactly one lineage traversal per unique completed LCA; incomplete known
    # LCAs never enter this cache or receive a biological source assignment.
    ranks = [*isobaric_taxonomy.RANKS, *(f"{rank}_taxid" for rank in isobaric_taxonomy.RANKS)]
    annotations = pd.DataFrame(rows, columns=["taxid", "source_group", *ranks])
    result = table.merge(annotations, on="taxid", how="left", validate="m:1")
    result["source_group"] = result["source_group"].fillna("unresolved").astype("string")
    for rank in isobaric_taxonomy.RANKS:
        result[rank] = result[rank].astype("string")
        result[f"{rank}_taxid"] = result[f"{rank}_taxid"].astype("Int64")
    _require(
        result.loc[result["taxonomy_incomplete"], ranks].isna().all().all(),
        "Incomplete peptide received resolved taxonomy",
    )
    return result


def _annotate(table: pd.DataFrame, baseline_species_support: set[int]) -> pd.DataFrame:
    table = table.copy()
    table["catalogue_only"] = table["catalogue"] & ~table["appended"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    result = species_contribution.annotate_species(table, baseline_species_support)
    result["beyond_uhgp90"] &= result["uhgp_search_complete"] & result["population_coverage_complete"]
    return result


def _species_counts(table: pd.DataFrame) -> pd.DataFrame:
    counts = species_contribution.species_counts(table)
    resolved = table.loc[table["species"].notna()]
    sources = resolved[["species_taxid", "source_group"]].drop_duplicates()
    _require(not sources["species_taxid"].duplicated().any(), "One species has conflicting source groups")
    outside = resolved.groupby("species_taxid", as_index=False)["outside_catalogue"].sum()
    outside = outside.rename(columns={"outside_catalogue": "outside_catalogue_peptides"})
    return counts.merge(sources, on="species_taxid", how="left", validate="1:1").merge(
        outside, on="species_taxid", how="left", validate="1:1"
    )


def _evidence(evidence_path: Path, preparation: dict, inputs: dict, table: pd.DataFrame) -> pd.DataFrame:
    _bound_identity(preparation["population_census"], evidence_path)
    evidence = pd.read_parquet(evidence_path, columns=["sample", "norm", "catalogue", "appended"])
    _require(
        not evidence[["sample", "norm"]].isna().any().any() and not evidence.duplicated(["sample", "norm"]).any(),
        "Duplicate or null per-run peptide membership",
    )
    for column in ("catalogue", "appended"):
        _require(
            evidence[column].dtype == bool and evidence[column].notna().all(), f"Invalid evidence column: {column}"
        )
    _require((evidence["catalogue"] | evidence["appended"]).all(), "Evidence contains an unowned peptide")
    samples = set(inputs["analysis_identity"]["cohort"]["samples"])
    _require(set(evidence["sample"]) == samples, "Evidence cohort differs from bound original cohort")
    for arm in ("uhgp90_standard", "uhgp90"):
        _require(set(inputs["searches"][arm]) == samples, f"Search cohort differs: {arm}")
    prepared = {Path(item["evidence"]["path"]).stem: item for item in preparation["evidence"]}
    _require(set(prepared) == samples and len(prepared) == len(preparation["evidence"]), "Prepared run cohort differs")
    emitted = 0
    for sample, group in evidence.groupby("sample", sort=True):
        item = prepared[sample]
        _require(item["complete"] is True and item["sampled"] is False, f"Incomplete evidence: {sample}")
        for source in ("catalogue", "appended"):
            counts = item["counts"][source]
            n = int(group[source].sum())
            _require(
                n == counts["unique_normalized_peptides"] == counts["emitted_unique_normalized_peptides"],
                f"Per-run population differs: {sample}/{source}",
            )
            _require(
                counts["missing"] == counts["sampled"] == 0 and counts["accepted"] == counts["emitted"],
                f"Per-run observation coverage differs: {sample}/{source}",
            )
            emitted += counts["emitted"]
    _require(emitted == EXPECTED_PSMS, "Prepared accepted PSM counts differ")
    cohort = species_contribution.peptide_populations(evidence).set_index("norm")
    actual = table.set_index("norm")
    _require(set(cohort.index) == set(actual.index), "Evidence and mapping peptide unions differ")
    _require(
        cohort[["catalogue", "appended"]].eq(actual.loc[cohort.index, ["catalogue", "appended"]]).all().all(),
        "Cohort catalogue/appended population flags differ",
    )
    return evidence


def _ingest_baseline_outcomes(
    db: sqlite3.Connection, reduction: dict, attribution: Callable[[list[int]], dict]
) -> None:
    counts = Counter()
    with Path(reduction["files"]["psm_maps.tsv"]["path"]).open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            _require(row["source"] in ("canonical", "denovo"), "Not a legacy baseline owner population")
            counts[f"{row['source']}:{row['status']}"] += 1
            if row["source"] != "canonical":
                continue
            flags = {}
            for key in ("search_complete", "uniref_search_complete", "uhgp_search_complete", "taxonomy_complete"):
                _require(row[key] in ("True", "False"), f"Invalid baseline boolean: {key}")
                flags[key] = row[key] == "True"
            raw = json.loads(row["raw_taxids"])
            _require(
                isinstance(raw, list) and all(type(t) is int and t > 0 for t in raw), "Invalid baseline raw TaxIDs"
            )
            values = attribution(raw)
            _require(
                flags["taxonomy_complete"] == values["taxonomy_complete"]
                and json.loads(row["invalid_taxids"]) == values["invalid_taxids"],
                "Baseline invalid taxonomy evidence differs",
            )
            _require(
                flags["search_complete"] == (flags["uniref_search_complete"] and flags["uhgp_search_complete"]),
                "Baseline owner search gates differ",
            )
            _require(
                row["status"]
                == runner.result_status(
                    search_complete=flags["search_complete"],
                    taxonomy_complete=values["taxonomy_complete"],
                    has_hits=bool(raw),
                ),
                "Baseline owner status differs",
            )
            db.execute(
                "INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    int(row["owner_id"]),
                    row["sample"],
                    row["spectrum"],
                    row["norm"],
                    int(row["pattern_id"]),
                    flags["search_complete"],
                    flags["uniref_search_complete"],
                    flags["uhgp_search_complete"],
                    row["evidence_status"],
                ),
            )
            db.executemany("INSERT OR IGNORE INTO taxa VALUES(?,?)", ((row["norm"], taxid) for taxid in raw))
    _require(dict(counts) == reduction["psm_counts"], "Baseline PSM outcome population differs")


def _build_baseline(
    mapping: Path, preparation: dict, inputs: dict, output: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Re-reduce only proven legacy AN\u2212 owners, never the mixed peptide LCAs."""
    old, _, reduction, original, identities = _validate_mapping(mapping, legacy_baseline=True)
    _require(old["input_manifest"] == inputs["original_inputs"], "Baseline binds another original cohort")
    for key in ("references", "auxiliary_taxonomy"):
        _require(old[key] == preparation[key], f"Baseline taxonomy/reference differs: {key}")
    _bound_identity(old["population_census"])
    evidence = pd.read_parquet(old["population_census"]["path"])
    _require(
        not evidence.duplicated(["sample", "norm"]).any()
        and not evidence[["sample", "norm"]].isna().any().any()
        and evidence["norm"].ne("").all()
        and evidence["canonical"].dtype == bool
        and evidence["canonical"].notna().all(),
        "Invalid original AN\u2212 memberships",
    )
    memberships = evidence.loc[evidence["canonical"], ["sample", "norm"]].copy()
    _require(set(memberships["sample"]) == set(inputs["searches"]["uhgp90"]), "Baseline cohort differs")
    database_identity = old["files"]["mapping.sqlite"]
    temporary = output / ".baseline.building.sqlite"
    _require(not temporary.exists(), "Uncommitted baseline workspace exists")
    db = sqlite3.connect(temporary, uri=True)
    csv.field_size_limit(sys.maxsize)
    attribution = runner.taxonomy_resolver(old)
    try:
        db.execute("ATTACH DATABASE ? AS prepared", (Path(database_identity["path"]).resolve().as_uri() + "?mode=ro",))
        db.executescript("""
            CREATE TABLE outcomes(owner_id INTEGER PRIMARY KEY, sample TEXT, spectrum TEXT, norm TEXT,
                pattern_id INTEGER, search_complete INTEGER, uniref_complete INTEGER, uhgp_complete INTEGER,
                evidence_status TEXT);
            CREATE INDEX outcomes_norm ON outcomes(norm);
            CREATE TABLE taxa(norm TEXT, taxid INTEGER, PRIMARY KEY(norm,taxid));
            CREATE TABLE memberships(sample TEXT, norm TEXT, PRIMARY KEY(sample,norm));
        """)
        db.executemany("INSERT INTO memberships VALUES(?,?)", memberships.itertuples(index=False, name=None))
        _require(
            not db.execute("""
            SELECT sample,norm FROM prepared.population WHERE source='canonical'
            EXCEPT SELECT sample,norm FROM memberships
        """).fetchone()
            and not db.execute("""
            SELECT sample,norm FROM memberships EXCEPT
            SELECT sample,norm FROM prepared.population WHERE source='canonical'
        """).fetchone(),
            "Baseline census and prepared memberships differ",
        )
        _ingest_baseline_outcomes(db, reduction, attribution)
        _require(
            not db.execute("""
            SELECT 1 FROM prepared.owners o LEFT JOIN outcomes r USING(owner_id)
            WHERE o.source='canonical' AND (r.owner_id IS NULL OR o.sample!=r.sample
                OR o.spectrum!=r.spectrum OR o.norm!=r.norm OR o.pattern_id!=r.pattern_id
                OR o.status!=r.evidence_status) LIMIT 1
        """).fetchone(),
            "Baseline omitted or changed an AN\u2212 owner",
        )
        _require(
            not db.execute("""
            SELECT 1 FROM outcomes r LEFT JOIN prepared.owners o USING(owner_id)
            WHERE o.owner_id IS NULL OR o.source!='canonical' LIMIT 1
        """).fetchone(),
            "Baseline contains an unbound owner",
        )
        db.executescript("""
            CREATE TABLE coverage AS
                SELECT m.norm,min(COALESCE(s.complete,0)=1 AND EXISTS(
                    SELECT 1 FROM outcomes r WHERE r.sample=m.sample AND r.norm=m.norm)) AS complete
                FROM memberships m LEFT JOIN prepared.evidence_scope s
                    ON s.sample=m.sample AND s.source='canonical' GROUP BY m.norm;
            CREATE UNIQUE INDEX coverage_norm ON coverage(norm);
            CREATE TABLE owner_summary AS
                SELECT r.norm,count(*) AS owners,min(r.search_complete AND o.evidence_complete) AS full,
                    min(r.uniref_complete AND o.evidence_complete) AS uniref,
                    min(r.uhgp_complete AND o.evidence_complete) AS uhgp
                FROM outcomes r JOIN prepared.owners o USING(owner_id) GROUP BY r.norm;
            CREATE UNIQUE INDEX owner_summary_norm ON owner_summary(norm);
        """)
        rows = []
        for norm, covered, owners, full, uniref, uhgp in db.execute("""
            SELECT c.norm,c.complete,COALESCE(o.owners,0),o.full,o.uniref,o.uhgp
            FROM coverage c LEFT JOIN owner_summary o USING(norm) ORDER BY c.norm
        """):
            raw = [row[0] for row in db.execute("SELECT taxid FROM taxa WHERE norm=? ORDER BY taxid", (norm,))]
            values = attribution(raw)
            search = bool(covered and full)
            complete = search and values["taxonomy_complete"]
            lca = values["known_hit_lca"] if complete else None
            rows.append(
                {
                    "norm": norm,
                    "owner_count": owners,
                    "population_coverage_complete": bool(covered),
                    "search_complete": search,
                    "uniref_search_complete": bool(covered and uniref),
                    "uhgp_search_complete": bool(covered and uhgp),
                    "taxonomy_complete": values["taxonomy_complete"],
                    "taxonomy_incomplete": not complete,
                    "status": runner.result_status(
                        search_complete=search, taxonomy_complete=values["taxonomy_complete"], has_hits=bool(raw)
                    ),
                    "raw_taxids": json.dumps(raw),
                    "invalid_taxids": json.dumps(values["invalid_taxids"]),
                    "invalid_taxid_count": len(values["invalid_taxids"]),
                    "known_hit_lca": values["known_hit_lca"],
                    "all_hit_lca": lca,
                    "taxid": lca or 0,
                    "uniref_hit": bool(raw),
                }
            )
        baseline = _rank_annotations(pd.DataFrame(rows), old)
        expected_owners = sum(
            run["validated_counts"]["background"] for run in original["searches"]["uhgp90_standard"].values()
        )
        _require(int(baseline["owner_count"].sum()) == expected_owners, "Baseline accepted owner denominator differs")
        _require(set(baseline["norm"]) == set(memberships["norm"]), "Baseline dropped a census peptide")
        species_contribution._atomic_parquet(baseline, output / "baseline_peptide_lca.parquet")
        species_contribution._atomic_parquet(memberships, output / "baseline_memberships.parquet")
        record = {
            "schema": "anchor_anminus_comparison/v1",
            "scientific_model": runner.MODEL,
            "execution_complete": True,
            "source": "canonical",
            "search_arm": "uhgp90_standard",
            "inputs": {
                **identities,
                "prepared_database": database_identity,
                "census": old["population_census"],
                "original_input_manifest": old["input_manifest"],
            },
            "references": old["references"],
            "auxiliary_taxonomy": old["auxiliary_taxonomy"],
            "outputs": {
                name: runner.identity(output / name)
                for name in ("baseline_peptide_lca.parquet", "baseline_memberships.parquet")
            },
            "owner_count": expected_owners,
            "peptide_count": len(baseline),
            "status_counts": baseline["status"].value_counts().to_dict(),
            "population_coverage_incomplete": int((~baseline["population_coverage_complete"]).sum()),
            "semantics": "Only source=canonical legacy PSM raw TaxIDs are reduced across all AN\u2212 owners. Incomplete owners, invalid taxa and membership gates remain. Per-run support uses this AN\u2212 cohort taxonomy plus AN\u2212 sample membership; lack of support is not biological absence.",
            "producer": runner.identity(__file__),
        }
        runner.write_json(output / "BASELINE.json", record)
        return baseline, memberships, record
    finally:
        db.close()
        temporary.unlink(missing_ok=True)


def build_figure_data(
    mapping: Path, catalogue_output: Path, evidence_path: Path, output: Path, *, baseline_mapping: Path
) -> dict:
    """Build AN+-only tables with a separately reduced AN\u2212 comparison.

    Parameters
    ----------
    mapping : pathlib.Path
        Completed AN+ spectrum-constrained preparation, scan and reduction.
    catalogue_output : pathlib.Path
        Completed owner-window human/cRAP exclusion bound to that reduction.
    evidence_path : pathlib.Path
        New AN+ census, bound by the preparation and local input manifest.
    output : pathlib.Path
        Fresh destination for figure tables and comparison artifacts.
    baseline_mapping : pathlib.Path
        Explicit immutable legacy reduction containing source=canonical AN\u2212
        PSM outcomes and prepared owners. Mixed peptide LCAs are never reused.

    Returns
    -------
    dict
        Committed ``anchor_figure_data/v2`` manifest with bound output identities.
    """
    mapping, catalogue_output, evidence_path, output = map(Path, (mapping, catalogue_output, evidence_path, output))
    output.mkdir(parents=True, exist_ok=True)
    _require(
        not any((output / name).exists() for name in (*OUTPUT_NAMES, "DATA.json")),
        "Figure data output must be fresh; refusing to replace existing scientific tables",
    )
    preparation, _scan, reduction, inputs, identities = _validate_mapping(mapping)
    table = _read_peptides(mapping / "peptide_maps.tsv", reduction)
    # Count only lightweight PSM columns, never holding the raw TaxID unions.
    psm_counts = Counter()
    for chunk in pd.read_csv(
        mapping / "psm_maps.tsv",
        sep="\t",
        usecols=["source", "status"],
        dtype="string",
        keep_default_na=False,
        chunksize=100_000,
    ):
        psm_counts.update((chunk["source"] + ":" + chunk["status"]).value_counts().to_dict())
    _require(dict(psm_counts) == reduction["psm_counts"], "PSM TSV status counts disagree with reduction")
    source_counts = Counter()
    for key, count in psm_counts.items():
        source_counts[key.split(":", 1)[0]] += count
    _require(
        dict(source_counts) == {"catalogue": POPULATION["catalogue_psms"], "appended": POPULATION["appended_psms"]},
        "PSM assignment partitions differ from the AN+ population",
    )
    baseline, baseline_memberships, baseline_record = _build_baseline(
        Path(baseline_mapping), preparation, inputs, output
    )
    baseline_support = set(baseline["species_taxid"].dropna().astype(int))
    evidence = _evidence(evidence_path, preparation, inputs, table)
    presence, catalogue_identities = _catalogue(catalogue_output, identities, table["norm"])
    table = _rank_annotations(table, preparation).merge(presence, on="norm", how="left", validate="1:1")
    table = _annotate(table, baseline_support)
    _require(
        int(table["catalogue_only"].sum()) == 237_346 and int(table["appended"].sum()) == 166_379,
        "AN+ disjoint peptide partitions differ",
    )
    complete_absence = (
        table["population_coverage_complete"]
        & table["uhgp_search_complete"]
        & ~table["uhgp90_hit"]
        & table["host_crap_search_complete"]
        & ~table["host_crap_present"]
    )
    table["outside_catalogue"] = table["uniref_hit"] & complete_absence
    table["outside_catalogue_status"] = pd.Series("incomplete_exclusion", index=table.index, dtype="string")
    table.loc[complete_absence & ~table["uniref_hit"], "outside_catalogue_status"] = "no_known_uniref_hit"
    table.loc[table["outside_catalogue"], "outside_catalogue_status"] = "outside_catalogue"
    table.loc[table["uhgp90_hit"] | table["host_crap_present"], "outside_catalogue_status"] = "catalogue_present"
    cohort_counts = _species_counts(table)
    mapped = table.drop(columns=["catalogue", "appended", "catalogue_only", "shared_assignments", "an_only_species"])
    local = evidence.merge(mapped, on="norm", how="left", validate="m:1")
    baseline_local = baseline_memberships.merge(
        baseline[["norm", "species_taxid"]], on="norm", how="left", validate="m:1"
    )
    support_by_run = {
        sample: set(group["species_taxid"].dropna().astype(int))
        for sample, group in baseline_local.groupby("sample", sort=False)
    }
    annotated_runs = []
    by_run = []
    for sample, group in local.groupby("sample", sort=True):
        annotated = _annotate(group, support_by_run[sample])
        counts = _species_counts(annotated)
        annotated_runs.append(annotated)
        counts.insert(0, "sample", sample)
        by_run.append(counts)
    run_counts = pd.concat(by_run, ignore_index=True)
    # Per-run partitions and markers use local memberships, with cohort taxonomy.
    supplement = pd.concat(annotated_runs, ignore_index=True)
    _require(
        not supplement.duplicated(["sample", "norm"]).any() and len(supplement) == len(evidence),
        "Supplement changed per-run peptide membership",
    )
    species_contribution._atomic_parquet(table, output / OUTPUT_NAMES[0])
    species_contribution._atomic_parquet(supplement, output / OUTPUT_NAMES[3])
    for name, frame in ((OUTPUT_NAMES[1], cohort_counts), (OUTPUT_NAMES[2], run_counts)):
        temporary = output / f".{name}.tmp"
        frame.to_csv(temporary, index=False)
        temporary.replace(output / name)
    # Detect concurrent replacement of all bound runtime inputs before committing.
    for record in [
        *identities.values(),
        preparation["population_census"],
        catalogue_identities["manifest"],
        catalogue_identities["presence"],
    ]:
        _bound_identity(record, digest=False)
    record = {
        "schema": SCHEMA,
        "scientific_model": runner.MODEL,
        "complete": True,
        "execution_complete": True,
        "search_complete": reduction["search_complete"],
        "reference_search_completeness": reduction["reference_search_completeness"],
        "inputs": {
            **identities,
            "evidence": preparation["population_census"],
            "catalogue": catalogue_identities,
            "cohort_input_manifest": preparation["input_manifest"],
            "original_input_manifest": inputs["original_inputs"],
            "baseline": runner.identity(output / "BASELINE.json"),
            "references": preparation["references"],
            "auxiliary_taxonomy": preparation["auxiliary_taxonomy"],
        },
        "producer": {
            Path(module.__file__).name: runner.identity(module.__file__)
            for module in (runner, species_contribution, isobaric_taxonomy, figure_sources)
        },
        "producer_identity": runner.identity(__file__),
        "outputs": {name: runner.identity(output / name) for name in OUTPUT_NAMES},
        "denominator": len(table),
        "psm_denominator": EXPECTED_PSMS,
        "consumed_shards": sum(len(rows) for rows in reduction["consumed_shards"].values()),
        "cohort": sorted(evidence["sample"].unique().tolist()),
        "per_run_memberships": len(evidence),
        "population": POPULATION,
        "baseline_status_counts": baseline_record["status_counts"],
        "source_group_counts": table["source_group"].value_counts().to_dict(),
        "population_counts": {
            name: int(table[name].sum()) for name in ("catalogue", "appended", "catalogue_only", "shared_assignments")
        },
        "peptide_status_counts": reduction["peptide_counts"],
        "psm_status_counts": dict(psm_counts),
        "completion_counts": {
            name: {"true": int(table[name].sum()), "false": int((~table[name]).sum())}
            for name in (
                *BOOL_COLUMNS,
                "taxonomy_incomplete",
                "uniref_hit",
                "host_crap_present",
                "host_crap_search_complete",
                "beyond_uhgp90",
                "outside_catalogue",
            )
        },
        "outside_catalogue_status_counts": table["outside_catalogue_status"].value_counts().to_dict(),
        "rank_resolution_totals": {rank: int(table[rank].notna().sum()) for rank in isobaric_taxonomy.RANKS},
        "species_rows": len(cohort_counts),
        "species_by_run_rows": len(run_counts),
        "semantics": {
            "taxonomy": "All-hit NCBI LCA across every spectrum owner; only complete search and valid taxonomy yield ranks/source groups. Known-hit LCA is evidence only, never a completed attribution.",
            "uniref_hit": "Any known UniRef100 hit, including invalid-only TaxID evidence; not inferred from representative names.",
            "denominator": "Every cohort peptide remains, including incomplete search/taxonomy and complete no-hit outcomes.",
            "cohort": "AN+ catalogue/appended memberships; appended count precedence only. Every AN+ owner contributes taxonomy.",
            "per_run": "Local AN+ memberships and independent AN\u2212 species support; taxonomy in each arm remains its own complete cohort owner union.",
            "supplement": "Unique sample/norm AN+ memberships with local count partitions and local independent baseline markers, retaining cohort taxonomy.",
            "an_only_species": "Completed AN+ species without species-resolved support in the independently re-reduced AN\u2212 baseline. Descriptive lack of support, not biological absence; baseline incomplete outcomes are retained.",
            "outside_catalogue": "Positive UniRef evidence AND complete UHGP absence AND complete human/cRAP absence AND complete observation/population coverage; incomplete exclusion is explicitly labelled.",
            "beyond_uhgp90": "Positive UniRef evidence and UHGP absence only when UHGP search and observation/population coverage are complete.",
            "counts": "Full uncapped distinct-peptide support counts; descriptive evidence, not species-level FDR.",
            "shard_validation": "Exact consumed-versus-scan identity list equality plus frozen metadata; reduction and TSV SHA256 identities are verified. Raw hit shards and full FASTAs are not rescanned or rehashed.",
        },
    }
    runner.write_json(output / "DATA.json", record)
    return record


@app.command()
def build(
    mapping: Path = typer.Option(...),
    catalogue_output: Path = typer.Option(...),
    evidence_path: Path = typer.Option(...),
    baseline_mapping: Path = typer.Option(...),
    output: Path = typer.Option(...),
) -> None:
    """Build the runtime-validated spectrum-constrained Figure 5 data bundle."""
    build_figure_data(mapping, catalogue_output, evidence_path, output, baseline_mapping=baseline_mapping)


if __name__ == "__main__":
    app()
