"""Independent AN- reduction must not reuse mixed AN+/AN- peptide taxonomy."""

import csv
import json
import sqlite3
from collections import Counter

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import species_contribution
from outputs import anchor_figure_data as data
from outputs import anchor_mapping_runner as runner


@pytest.fixture
def baseline_case(tmp_path, monkeypatch):
    nodes = tmp_path / "nodes.dmp"
    names = tmp_path / "names.dmp"
    taxa = [
        (1, 1, "no rank", "root"),
        (2, 1, "superkingdom", "Bacteria"),
        (10, 2, "genus", "Genus"),
        (11, 10, "species", "Species A"),
        (12, 10, "species", "Species B"),
        (10239, 1, "no rank", "Viruses"),
        (206, 10239, "species", "Virus"),
    ]
    nodes.write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank, _ in taxa))
    names.write_text("".join(f"{taxid}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for taxid, _, _, name in taxa))
    auxiliary = {}
    for name in ("merged.dmp", "delnodes.dmp"):
        path = tmp_path / name
        path.write_text("")
        auxiliary[name] = runner.identity(path)
    original = {
        "schema": "metaproteomics_isobaric_taxonomy/v1",
        "mapping": species_contribution.MAPPING_RULES,
        "searches": {
            "uhgp90_standard": {
                "a": {"validated_counts": {"background": 6}},
                "b": {"validated_counts": {"background": 1}},
            }
        },
    }
    original_path = tmp_path / "ORIGINAL.json"
    runner.write_json(original_path, original)
    # Shared's appended owner would broaden the mixed peptide LCA to genus.
    owners = [
        (1, "a", "canonical", "SHARED", [11], True),
        (2, "a", "denovo", "SHARED", [12], True),
        (3, "a", "canonical", "BROAD", [11], True),
        (4, "a", "canonical", "BROAD", [12], True),
        (5, "a", "canonical", "INVALID", [11, 999], True),
        (6, "a", "canonical", "UNSEEDED", [11], False),
        (7, "a", "canonical", "VIRAL", [206], True),
        (8, "b", "canonical", "NOCOVER", [11], True),
    ]
    census = pd.DataFrame(
        [
            {"sample": sample, "norm": norm, "canonical": source == "canonical", "denovo": source == "denovo"}
            for _, sample, source, norm, _, _ in owners
        ]
    )
    census = census.groupby(["sample", "norm"], as_index=False)[["canonical", "denovo"]].any()
    census_path = tmp_path / "census.parquet"
    census.to_parquet(census_path, index=False)
    database = tmp_path / "mapping.sqlite"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE owners(owner_id INTEGER PRIMARY KEY, sample TEXT, source TEXT, spectrum TEXT,
                norm TEXT, pattern_id INTEGER, evidence_complete INTEGER, status TEXT);
            CREATE TABLE population(sample TEXT, norm TEXT, source TEXT);
            CREATE TABLE evidence_scope(sample TEXT, source TEXT, complete INTEGER);
        """)
        db.executemany(
            "INSERT INTO owners VALUES(?,?,?,?,?,?,?,?)",
            [
                (owner, sample, source, f"s{owner}", norm, owner, True, "ready" if full else "no_seed")
                for owner, sample, source, norm, _, full in owners
            ],
        )
        db.executemany(
            "INSERT INTO population VALUES(?,?,?)",
            sorted({(sample, norm, source) for _, sample, source, norm, _, _ in owners}),
        )
        db.executemany(
            "INSERT INTO evidence_scope VALUES(?,?,?)",
            [("a", "canonical", 1), ("a", "denovo", 1), ("b", "canonical", 0)],
        )
    preparation = {
        "input_manifest": runner.identity(original_path),
        "population_census": runner.identity(census_path),
        "files": {"mapping.sqlite": runner.identity(database)},
        "auxiliary_taxonomy": auxiliary,
        "references": {"nodes": runner.identity(nodes), "names": runner.identity(names)},
    }
    attribution = runner.taxonomy_resolver(preparation)
    rows = []
    for owner, sample, source, norm, raw, complete in owners:
        values = attribution(raw)
        rows.append(
            {
                "owner_id": owner,
                "sample": sample,
                "source": source,
                "spectrum": f"s{owner}",
                "norm": norm,
                "pattern_id": owner,
                "evidence_status": "ready" if complete else "no_seed",
                "search_complete": complete,
                "uniref_search_complete": complete,
                "uhgp_search_complete": complete,
                "taxonomy_complete": values["taxonomy_complete"],
                "raw_taxids": json.dumps(raw),
                "invalid_taxids": json.dumps(values["invalid_taxids"]),
                "status": runner.result_status(
                    search_complete=complete, taxonomy_complete=values["taxonomy_complete"], has_hits=bool(raw)
                ),
            }
        )
    psm_path = tmp_path / "psm_maps.tsv"
    with psm_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    reduction = {
        "files": {"psm_maps.tsv": runner.identity(psm_path)},
        "psm_counts": dict(Counter(f"{row['source']}:{row['status']}" for row in rows)),
    }
    monkeypatch.setattr(data, "_validate_mapping", lambda *args, **kwargs: (preparation, {}, reduction, original, {}))
    inputs = {"original_inputs": preparation["input_manifest"], "searches": {"uhgp90": {"a": {}, "b": {}}}}
    output = tmp_path / "result"
    output.mkdir()
    return tmp_path, preparation, inputs, output, rows, reduction


def test_baseline_uses_all_and_only_baseline_owners_and_keeps_incomplete_outcomes(baseline_case):
    mapping, preparation, inputs, output, _, _ = baseline_case
    table, memberships, record = data._build_baseline(mapping, preparation, inputs, output)
    rows = table.set_index("norm")
    assert rows.loc["SHARED", "species_taxid"] == 11
    assert rows.loc["BROAD", "taxid"] == 10
    assert pd.isna(rows.loc["BROAD", "species_taxid"])
    assert rows.loc["INVALID", "status"] == "incomplete_taxonomy"
    assert rows.loc["INVALID", "invalid_taxid_count"] == 1
    assert rows.loc["UNSEEDED", "status"] == "incomplete_search_known_hits"
    assert rows.loc["NOCOVER", "status"] == "incomplete_search_known_hits"
    assert rows.loc[["INVALID", "UNSEEDED", "NOCOVER"], "species_taxid"].isna().all()
    assert rows.loc["VIRAL", "source_group"] == "viral"
    assert pd.isna(rows.loc["VIRAL", "phylum"])
    assert record["owner_count"] == 7
    assert record["population_coverage_incomplete"] == 1
    assert set(memberships["norm"]) == set(table["norm"])
    assert set(table["species_taxid"].dropna()) == {11, 206}


def test_baseline_rejects_an_omitted_owner_even_when_remaining_status_counts_match(baseline_case):
    mapping, preparation, inputs, output, rows, reduction = baseline_case
    remaining = [row for row in rows if row["owner_id"] != 3]
    psm_path = mapping / "psm_maps.tsv"
    with psm_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(remaining[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(remaining)
    reduction["files"]["psm_maps.tsv"] = runner.identity(psm_path)
    reduction["psm_counts"] = dict(Counter(f"{row['source']}:{row['status']}" for row in remaining))
    with pytest.raises(ValueError, match="omitted or changed"):
        data._build_baseline(mapping, preparation, inputs, output)
