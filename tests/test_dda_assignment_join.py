"""Preserve the independently selected native PIN and pepXML populations."""

import csv
import json
import os
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from lxml import etree

from scripts.dda_search import protein_assignments
from tests import test_dda_source_assignments_native as assignment_tests
from tests import test_metaproteomics_intact_msfragger as native_tests

native_runtime = native_tests.native_runtime


@pytest.fixture
def authentic_cases() -> list[dict]:
    fixture = Path(__file__).with_name("test_data") / "dda_pin_xml_join_fixture.json"
    return json.loads(fixture.read_text())["cases"]


def _raw_outputs(directory: Path, cases: list[dict]) -> Path:
    raw = directory / "toy.mgf"
    native_tests._mgf(raw, ["NGAGEGK"])
    with raw.with_suffix(".pin").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]["pin"]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(case["pin"] for case in cases)
    root = etree.Element("msms_pipeline_analysis")
    summary = etree.SubElement(root, "msms_run_summary", base_name="toy")
    for case in cases:
        summary.append(etree.fromstring(case["pepxml_query"].encode()))
    raw.with_suffix(".pepXML").write_bytes(etree.tostring(root, xml_declaration=True, encoding="UTF-8"))
    return raw


def _native_parents(cases: list[dict]) -> list[tuple[str, str]]:
    parents = {}
    for case in cases:
        sequence = protein_assignments._pin_form(case["pin"]["Peptide"])[0]
        for protein in case["pin"]["Proteins"].strip(";").split(";"):
            parents[protein] = json.loads(sequence)[0]
        query = etree.fromstring(case["pepxml_query"].encode())
        for hit in query.findall(".//{*}search_hit"):
            proteins = [hit.attrib["protein"], *(p.attrib["protein"] for p in hit.findall("{*}alternative_protein"))]
            parents.update((protein, hit.attrib["peptide"]) for protein in proteins)
    return list(parents.items())


def test_authentic_isobaric_choices_keep_both_populations(tmp_path, native_runtime, authentic_cases):
    parameters = native_tests._inputs(tmp_path, _native_parents(authentic_cases), use_all_mods_in_first_search="0")
    raw = _raw_outputs(tmp_path, authentic_cases)
    before = assignment_tests._scoring_snapshot(raw)
    java, _, adapter = native_runtime
    proof = protein_assignments.normalize_native_outputs(
        parameters, adapter, java.parent.parent, tmp_path, raw_files=[raw]
    )
    record = proof["files"][0]
    assert proof["requests"]["pin_rows"] == proof["requests"]["pepxml_hits"] == 5
    assert record["pin"]["counts"]["pepxml_joined_rows"] == record["pepxml"]["counts"]["pin_joined_hits"] == 4
    assert record["pin"]["counts"]["pepxml_unjoined_rows"] == record["pepxml"]["counts"]["pin_unjoined_hits"] == 1
    assert assignment_tests._scoring_snapshot(raw) == before
    assert "NGAGEGK" in assignment_tests._pin(raw.with_suffix(".pin"))[5]["Peptide"]
    assert assignment_tests._hits(raw.with_suffix(".pepXML"))[5].attrib["peptide"] == "GGANEGK"
    assert assignment_tests._pin(raw.with_suffix(".pin"))[6]["Label"] == "-1"
    assert proof["rows_dropped"] == 0
    assert protein_assignments.validate_assignment_certificate(tmp_path, parameters, adapter, [raw]) == proof


def test_multiple_xml_ranks_are_collected_without_detaching_siblings(tmp_path, authentic_cases):
    cases = deepcopy(authentic_cases[:1])
    query = etree.fromstring(cases[0]["pepxml_query"].encode())
    hit = deepcopy(query.find(".//{*}search_hit"))
    hit.attrib["hit_rank"] = "2"
    query.find("{*}search_result").append(hit)
    cases[0]["pepxml_query"] = etree.tostring(query, encoding="unicode")
    raw = _raw_outputs(tmp_path, cases)
    record = {"run": raw.stem, "pin": raw.with_suffix(".pin"), "pepxml": raw.with_suffix(".pepXML")}
    with closing(protein_assignments._owner_files(tmp_path / "ownership")) as population:
        counts = protein_assignments._requests(population, [record])
        ranks = {row["rank"] for row in protein_assignments.relations.scan_rows(population.row_owners)}
    assert counts["pin_rows"] == 1
    assert counts["pepxml_hits"] == 2
    assert ranks == {"1", "2"}


def test_missing_native_pin_identity_cannot_become_an_independent_unjoined_row(tmp_path, authentic_cases):
    raw = _raw_outputs(tmp_path, authentic_cases[:1])
    pin = raw.with_suffix(".pin")
    row = authentic_cases[0]["pin"]
    columns = [name for name in row if name != "rank"] + ["rank"]
    with pin.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerow(row[name] for name in columns[:-1])
    record = {"run": raw.stem, "pin": pin, "pepxml": raw.with_suffix(".pepXML")}
    with (
        closing(protein_assignments._owner_files(tmp_path / "ownership")) as population,
        pytest.raises(ValueError, match="identity fields must be non-NULL strings"),
    ):
        protein_assignments._requests(population, [record])
    assert not (tmp_path / "NATIVE_ASSIGNMENTS.json").exists()


def test_unmatched_xml_rank_is_preserved_and_normalized(tmp_path, native_runtime, authentic_cases):
    cases = deepcopy(authentic_cases)
    query = etree.fromstring(cases[0]["pepxml_query"].encode())
    hit = deepcopy(query.find(".//{*}search_hit"))
    hit.attrib["hit_rank"] = "2"
    query.find("{*}search_result").append(hit)
    cases[0]["pepxml_query"] = etree.tostring(query, encoding="unicode")
    parameters = native_tests._inputs(tmp_path, _native_parents(cases), use_all_mods_in_first_search="0")
    raw = _raw_outputs(tmp_path, cases)
    expected_scores = deepcopy(hit.attrib), [dict(score.attrib) for score in hit.findall("{*}search_score")]
    java, _, adapter = native_runtime
    proof = protein_assignments.normalize_native_outputs(
        parameters, adapter, java.parent.parent, tmp_path, raw_files=[raw]
    )
    assert proof["requests"]["pin_rows"] == 5
    assert proof["requests"]["pepxml_hits"] == 6
    record = proof["files"][0]
    assert record["pin"]["counts"]["pepxml_unjoined_rows"] == 1
    assert record["pepxml"]["counts"]["pin_unjoined_hits"] == 2
    root = etree.parse(raw.with_suffix(".pepXML"))
    hits = root.findall(".//{*}search_hit")
    assert len(hits) == 6
    rank_two = next(hit for hit in hits if hit.attrib["hit_rank"] == "2")
    assert rank_two.attrib["peptide"] == expected_scores[0]["peptide"]
    assert rank_two.attrib["calc_neutral_pep_mass"] == expected_scores[0]["calc_neutral_pep_mass"]
    assert [dict(score.attrib) for score in rank_two.findall("{*}search_score")] == expected_scores[1]
    assert proof["rows_dropped"] == 0


@pytest.mark.parametrize("fault", ["pin_total", "xml_total", "negative", "false_shared_hits", "noninteger"])
def test_invalid_join_accounting_is_rejected(fault):
    record = {
        "pin": {"counts": {"rows": 5, "pepxml_joined_rows": 4, "pepxml_unjoined_rows": 1}},
        "pepxml": {"counts": {"hits": 6, "pin_joined_hits": 4, "pin_unjoined_hits": 2}},
    }
    if fault == "pin_total":
        record["pin"]["counts"]["pepxml_unjoined_rows"] = 0
    elif fault == "xml_total":
        record["pepxml"]["counts"]["pin_unjoined_hits"] = 0
    elif fault == "negative":
        record["pin"]["counts"]["pepxml_joined_rows"] = -1
    elif fault == "false_shared_hits":
        record["pepxml"]["counts"].update(pin_joined_hits=5, pin_unjoined_hits=1)
    else:
        record["pin"]["counts"]["rows"] = 5.0
    with pytest.raises(ValueError):
        protein_assignments.validate_native_join_counts(record)


def test_private_lookup_mutation_fails_before_native_output_publication(
    tmp_path, native_runtime, authentic_cases, monkeypatch
):
    parameters = native_tests._inputs(tmp_path, _native_parents(authentic_cases), use_all_mods_in_first_search="0")
    raw = _raw_outputs(tmp_path, authentic_cases)
    original_inputs = {suffix: raw.with_suffix(suffix).read_bytes() for suffix in (".pin", ".pepXML")}
    original = protein_assignments._normalize_pin

    def mutate_after_normalization(path, run, population, owners, tallies):
        result = original(path, run, population, owners, tallies)
        payload = Path(population.owner_lookup.descriptor["payload"])
        before = payload.stat()
        value = payload.read_bytes()
        changed = bytes([value[0] ^ 1]) + value[1:]
        assert changed != value
        assert len(changed) == len(value)
        payload.write_bytes(changed)
        os.utime(payload, ns=(before.st_atime_ns, before.st_mtime_ns))
        return result

    monkeypatch.setattr(protein_assignments, "_normalize_pin", mutate_after_normalization)
    java, _, adapter = native_runtime
    with pytest.raises(ValueError, match="source or sidecar changed"):
        protein_assignments.normalize_native_outputs(parameters, adapter, java.parent.parent, tmp_path, raw_files=[raw])
    assert {suffix: raw.with_suffix(suffix).read_bytes() for suffix in (".pin", ".pepXML")} == original_inputs
    assert not (tmp_path / "NATIVE_ASSIGNMENTS.json").exists()
    assert not (tmp_path / "native_assignment_inventory.jsonl").exists()
