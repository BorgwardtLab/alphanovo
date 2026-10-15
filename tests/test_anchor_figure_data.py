"""Independent AN- reduction must not reuse mixed AN+/AN- peptide taxonomy."""

import csv
import json
from collections import Counter

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import file_relations as relations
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
        "accepted_counts": {"uhgp90_standard": {"a": {"catalogue": 6}, "b": {"catalogue": 1}}},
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
        (1, "a", "catalogue", "SHARED", [11], True),
        (2, "a", "appended", "SHARED", [12], True),
        (3, "a", "catalogue", "BROAD", [11], True),
        (4, "a", "catalogue", "BROAD", [12], True),
        (5, "a", "catalogue", "INVALID", [11, 999], True),
        (6, "a", "catalogue", "UNSEEDED", [11], False),
        (7, "a", "catalogue", "VIRAL", [206], True),
        (8, "b", "catalogue", "NOCOVER", [11], True),
    ]
    census = pd.DataFrame(
        [
            {"sample": sample, "norm": norm, "catalogue": source == "catalogue", "appended": source == "appended"}
            for _, sample, source, norm, _, _ in owners
        ]
    )
    census = census.groupby(["sample", "norm"], as_index=False)[["catalogue", "appended"]].any()
    census_path = tmp_path / "census.parquet"
    census.to_parquet(census_path, index=False)
    graph_rows = {
        "owners": [
            {
                "owner_id": owner,
                "sample": sample,
                "source": source,
                "spectrum": f"s{owner}",
                "norm": norm,
                "pattern_id": owner,
                "evidence_complete": True,
                "status": "ready" if full else "no_seed",
                "evidence": "{}",
                "search_arm": "uhgp90_standard",
            }
            for owner, sample, source, norm, _, full in owners
        ],
        "population": [
            {"sample": sample, "norm": norm, "source": source}
            for sample, norm, source in sorted({(sample, norm, source) for _, sample, source, norm, _, _ in owners})
        ],
        "evidence_scope": [
            {"sample": sample, "source": source, "complete": complete, "sampled": 0}
            for sample, source, complete in [
                ("a", "catalogue", True),
                ("a", "appended", True),
                ("b", "catalogue", False),
            ]
        ],
    }
    files = {}
    for name, values in graph_rows.items():
        path = tmp_path / f"{name}.parquet"
        relations.write_rows(path, runner.NATIVE_SCHEMAS[name], values)
        files[path.name] = runner.identity(path)
    original["original_inputs"] = runner.identity(original_path)
    preparation = {
        "input_manifest": runner.identity(original_path),
        "population_census": runner.identity(census_path),
        "files": files,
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


def test_filtered_evidence_preserves_declared_zero_qualifying_run(tmp_path):
    evidence_path = tmp_path / "evidence.parquet"
    frame = pd.DataFrame([{"sample": "a", "norm": "PEPTIDEK", "catalogue": True, "appended": False}])
    frame.to_parquet(evidence_path, index=False)
    inputs = {
        "analysis_identity": {"cohort": {"samples": ["a", "zero"]}},
        "accepted_counts": {"uhgp90": {"a": {"catalogue": 1, "appended": 0}, "zero": {"catalogue": 0, "appended": 0}}},
        "searches": {arm: {"a": {}, "zero": {}} for arm in ("uhgp90", "uhgp90_standard")},
    }
    prepared = {
        "population_census": runner.identity(evidence_path),
        "population": {"accepted_psms": 1},
        "evidence": [
            {
                "evidence": {"path": str(tmp_path / f"{sample}.parquet")},
                "complete": True,
                "sampled": False,
                "counts": {
                    source: {
                        "accepted": accepted,
                        "emitted": accepted,
                        "missing": 0,
                        "sampled": 0,
                        "unique_normalized_peptides": accepted,
                        "emitted_unique_normalized_peptides": accepted,
                    }
                    for source, accepted in inputs["accepted_counts"]["uhgp90"][sample].items()
                },
            }
            for sample in ("a", "zero")
        ],
    }
    table = frame.drop(columns="sample")
    returned = data._evidence(evidence_path, prepared, inputs, table)
    pd.testing.assert_frame_equal(returned, frame)
    prepared["evidence"][1]["complete"] = False
    with pytest.raises(ValueError, match="Incomplete evidence: zero"):
        data._evidence(evidence_path, prepared, inputs, table)


def test_standard_reduction_preserves_zero_qualifying_run_without_inventing_peptide_absence(baseline_case):
    mapping, preparation, inputs, output, _, _ = baseline_case
    # The original completion remains nominally accepted; the explicit additional filter removes this run.
    inputs["searches"]["uhgp90"]["zero"] = {}
    original = runner.read_json(preparation["input_manifest"]["path"])
    original["accepted_counts"]["uhgp90_standard"]["zero"] = {"catalogue": 0, "appended": 0}
    original["searches"]["uhgp90_standard"]["zero"] = {"validated_counts": {"background": 2}}
    # The fixture's validated original object is shared with the production reader.
    original_graph = data._validate_mapping(mapping, baseline=True)[3]
    original_graph.update(original)
    table, memberships, record = data._build_baseline(mapping, preparation, inputs, output)
    assert record["owner_count"] == 7
    assert len(table) == 6
    assert set(memberships["sample"]) == {"a", "b"}
    assert "zero" not in set(table["norm"])
    assert table.set_index("norm").loc["NOCOVER", "status"] == "incomplete_search_known_hits"


@pytest.mark.parametrize("empty_augmented", [False, True])
def test_per_run_comparison_accepts_zero_filtered_standard_support(baseline_case, empty_augmented):
    mapping, preparation, inputs, output, _, _ = baseline_case
    baseline, memberships, _ = data._build_baseline(mapping, preparation, inputs, output)
    local = baseline.loc[baseline["norm"].eq("SHARED")].copy()
    local["sample"] = "empty_baseline"
    local["catalogue"] = False
    local["appended"] = True
    local["uhgp90_hit"] = False
    local["outside_catalogue"] = False
    if empty_augmented:
        local = local.iloc[:0]
    counts, supplement = data._per_run_tables(local, baseline, memberships, ["a", "b", "empty_baseline", "zero"])
    assert len(supplement) == len(local)
    assert set(supplement["sample"]) <= {"empty_baseline"}
    assert int(counts["total_peptides"].sum()) == len(local)
    if empty_augmented:
        assert counts.empty
        assert pd.api.types.is_bool_dtype(supplement["catalogue"].dtype)
    else:
        assert supplement["an_only_species"].all()
        assert set(counts["sample"]) == {"empty_baseline"}
