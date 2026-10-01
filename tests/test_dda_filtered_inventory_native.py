"""Prove filtered exports retain exact native chemistry and every source occurrence."""

import json
import sqlite3
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from lxml import etree

from scripts.dda_search import peptide_inputs, protein_assignments
from tests import test_dda_assignment_join as join_tests
from tests import test_metaproteomics_intact_msfragger as native_tests

native_runtime = native_tests.native_runtime
authentic_cases = join_tests.authentic_cases


def _export(runtime, parameters: Path, output: Path, requests: Path | None = None, *, native: bool = False):
    java, _, adapter = runtime
    command = [str(java), "-Xmx2G", "-jar", str(adapter), "--export-forms", str(parameters), str(output)]
    if requests is not None:
        command.append(str(requests))
    if native:
        command.append("--native")
    return subprocess.run(command, check=False, capture_output=True, text=True, timeout=120)  # noqa: S603


@pytest.mark.parametrize("native", [False, True])
def test_filtered_export_is_exact_native_subset_with_complete_owner_arrays(tmp_path, native_runtime, native):
    parameters = native_tests._inputs(
        tmp_path,
        [
            ("reference_nterm", "MMACDIILKPEPTIDER"),
            ("reference_shared", "MMACDLLLKPEPTIDER"),
            ("reference_repeated", "MMACDIILKMMACDIILK"),
            (native_tests.AN_ID, "MMACDIILK"),
            (f"rev_{native_tests.AN_ID}", "MMACDLLLK"),
            ("a|alphanovo_substring", "MMACDIILKAAAAAAK"),
        ],
    )
    complete = tmp_path / "complete.jsonl"
    result = _export(native_runtime, parameters, complete, native=native)
    assert result.returncode == 0, result.stdout + result.stderr
    forms = [json.loads(line) for line in complete.read_text().splitlines()]
    keys = {
        protein_assignments._key(form["sequence"], acetyl=form["acetyl"], oxidation=form["oxidation_sites"])
        for form in forms
        if form["sequence"].replace("I", "L") == "MMACDLLLK"
    }
    assert any(json.loads(key)[1] for key in keys)
    assert any(json.loads(key)[2] for key in keys)
    requests = tmp_path / "requests.jsonl"
    requests.write_text("".join(key + "\n" for key in sorted(keys)))
    output = tmp_path / "filtered.jsonl"
    result = _export(native_runtime, parameters, output, requests, native=native)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = [
        form
        for form in forms
        if protein_assignments._key(form["sequence"], acetyl=form["acetyl"], oxidation=form["oxidation_sites"]) in keys
    ]
    actual = [json.loads(line) for line in output.read_text().splitlines()]
    assert actual == expected
    assert output.read_bytes() == b"".join(
        line for line in complete.read_bytes().splitlines(keepends=True) if json.loads(line) in expected
    )
    if not native:
        occurrences = [
            owner
            for form in actual
            if not form["acetyl"] and not form["oxidation_sites"]
            for owner in form["occurrences"]
        ]
        owners = {owner["protein_id"] for owner in occurrences}
        assert {native_tests.AN_ID, f"rev_{native_tests.AN_ID}", "reference_nterm", "reference_shared"} <= owners
        assert "a|alphanovo_substring" not in owners
        assert {owner["start0"] for owner in occurrences if owner["protein_id"] == "reference_repeated"} == {0, 9}
    audit = json.loads(output.with_name(output.name + ".audit.json").read_text())
    assert audit["counts"]["unique_forms"] == len(forms)
    assert audit["exported_forms"] == len(actual)
    assert audit["exported_occurrences"] == sum(len(form["occurrences"]) for form in actual)
    assert audit["requests"] == peptide_inputs.file_identity(requests)
    assert audit["requested_forms"] == len(keys)


@pytest.mark.parametrize("request_text", ["", '["AAAAAAAA",false,[]]\n'])
def test_empty_filtered_export_still_certifies_full_native_census(tmp_path, native_runtime, request_text):
    parameters = native_tests._inputs(tmp_path, [("reference", "MMPEPTIDER")])
    complete, output, requests = (tmp_path / name for name in ("complete.jsonl", "filtered.jsonl", "requests.jsonl"))
    result = _export(native_runtime, parameters, complete)
    assert result.returncode == 0, result.stdout + result.stderr
    requests.write_text(request_text)
    result = _export(native_runtime, parameters, output, requests)
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_bytes() == b""
    audit = json.loads(output.with_name(output.name + ".audit.json").read_text())
    assert audit["counts"]["unique_forms"] == len(complete.read_text().splitlines()) > 0
    assert audit["exported_forms"] == 0


@pytest.mark.parametrize(
    "request_text",
    [
        '["MMPEPTLDER",false,[2,1]]\n',
        '["MMPEPTLDER",false,[1,1]]\n',
        '["MMPEPTLDER",false,[3]]\n',
        '["MMPEPTIDER",false,[]]\n',
        '["MMPEPTLDER",0,[]]\n',
        '["MMPEPTLDER",false,[1.0]]\n',
        '["MMPEPTLDER",false,[]]\n["MMPEPTLDER",false,[]]\n',
    ],
)
def test_invalid_filter_fails_before_certifying_absence(tmp_path, native_runtime, request_text):
    parameters = native_tests._inputs(tmp_path, [("reference", "MMPEPTIDER")])
    output, requests = tmp_path / "filtered.jsonl", tmp_path / "requests.jsonl"
    requests.write_text(request_text)
    result = _export(native_runtime, parameters, output, requests)
    assert result.returncode != 0
    assert not output.with_name(output.name + ".audit.json").exists()


def test_parallel_inventory_preserves_native_populations_and_restores_whole_an_owners(
    tmp_path, native_runtime, authentic_cases, monkeypatch
):
    monkeypatch.setattr(protein_assignments, "CHUNK_BYTES", 128)
    entries = [
        *join_tests._native_parents(authentic_cases),
        ("a|alphanovo_restored", "NGAGEGK"),
        ("a|alphanovo_substring", "NGAGEGKAAAAAAK"),
        ("rev_a|alphanovo_restored", "GGANEGK"),
    ]
    java, _, adapter = native_runtime
    results = []
    for workers in (1, 2):
        stage = tmp_path / f"workers-{workers}"
        parameters = native_tests._inputs(stage, entries, use_all_mods_in_first_search="0")
        raw = join_tests._raw_outputs(stage, authentic_cases)
        proof = protein_assignments.normalize_native_outputs(
            parameters,
            adapter,
            java.parent.parent,
            stage,
            raw_files=[raw],
            inventory_workers=workers,
            inventory_heap_gb=2,
            inventory_native_threads=1,
        )
        assert proof["rows_dropped"] == 0
        assert len(proof["inventory"]["chunks"]) > 2
        results.append((proof, [raw.with_suffix(suffix).read_bytes() for suffix in (".pin", ".pepXML")]))
    serial, parallel = (result[0] for result in results)
    assert results[0][1] == results[1][1]
    assert (
        Path(serial["inventory"]["offered_forms"]["path"]).read_bytes()
        == Path(parallel["inventory"]["offered_forms"]["path"]).read_bytes()
    )
    assert serial["requests"] == parallel["requests"]
    assert serial["label_counts"] == parallel["label_counts"]
    assert serial["rejected_owners"] == parallel["rejected_owners"]
    for baseline, accelerated in zip(serial["inventory"]["chunks"], parallel["inventory"]["chunks"], strict=True):
        assert baseline["database"]["sha256"] == accelerated["database"]["sha256"]
        assert baseline["counts"] == accelerated["counts"]
    owners = {
        row["protein"]
        for line in Path(parallel["inventory"]["offered_forms"]["path"]).read_text().splitlines()
        if (row := json.loads(line))["form"][0] == "NGAGEGK"
    }
    assert "a|alphanovo_restored" in owners
    assert "a|alphanovo_substring" not in owners


def _acquisition_outputs(stage: Path, cases: list[dict], name: str) -> Path:
    raw = join_tests._raw_outputs(stage, cases)
    renamed = stage / f"{name}.mgf"
    for suffix in (".mgf", ".pin", ".pepXML"):
        raw.with_suffix(suffix).replace(renamed.with_suffix(suffix))
    return renamed


def test_parallel_acquisitions_preserve_complete_union_requests_and_exact_outputs(
    tmp_path, native_runtime, authentic_cases
):
    java, _, adapter = native_runtime
    entries = [*join_tests._native_parents(authentic_cases), ("a|alphanovo_restored", "NGAGEGK")]
    results = []
    for workers in (1, 2):
        stage = tmp_path / f"acquisition-workers-{workers}"
        parameters = native_tests._inputs(stage, entries, use_all_mods_in_first_search="0")
        raw_files = [
            _acquisition_outputs(stage, cases, name)
            for cases, name in ((authentic_cases, "first"), (authentic_cases[:2], "second"))
        ]
        proof = protein_assignments.normalize_native_outputs(
            parameters,
            adapter,
            java.parent.parent,
            stage,
            raw_files=raw_files,
            inventory_workers=workers,
            inventory_heap_gb=2,
            inventory_native_threads=1,
        )
        outputs = [raw.with_suffix(suffix).read_bytes() for raw in raw_files for suffix in (".pin", ".pepXML")]
        results.append((proof, outputs))
    serial, parallel = [value[0] for value in results]
    assert results[0][1] == results[1][1]
    assert serial["requests"] == parallel["requests"]
    assert serial["requests"]["pin_rows"] == 7
    assert serial["requests"]["pepxml_hits"] == 7
    assert serial["label_counts"] == parallel["label_counts"]
    assert serial["rejected_owners"] == parallel["rejected_owners"]
    assert serial["inventory"]["offered_forms"]["sha256"] == parallel["inventory"]["offered_forms"]["sha256"]
    assert [row["run"] for row in parallel["files"]] == ["first", "second"]
    assert parallel["profile"]["acquisition_workers"] == 2
    for first, second in zip(serial["files"], parallel["files"], strict=True):
        for kind in ("pin", "pepxml"):
            assert first[kind]["counts"] == second[kind]["counts"]
            assert first[kind]["score_fingerprint"] == second[kind]["score_fingerprint"]


@pytest.mark.parametrize("failure", ["requests", "normalization"])
def test_failed_acquisition_worker_preserves_every_original_native_file(
    tmp_path, native_runtime, authentic_cases, failure
):
    java, _, adapter = native_runtime
    parameters = native_tests._inputs(
        tmp_path, join_tests._native_parents(authentic_cases), use_all_mods_in_first_search="0"
    )
    cases = deepcopy(authentic_cases[:1])
    if failure == "requests":
        cases[0]["pin"]["Peptide"] = "unparseable"
    else:
        query = etree.fromstring(cases[0]["pepxml_query"].encode())
        query.find("{*}search_result").append(deepcopy(query.find(".//{*}search_hit")))
        cases[0]["pepxml_query"] = etree.tostring(query, encoding="unicode")
    raw_files = [
        _acquisition_outputs(tmp_path, authentic_cases, "first"),
        _acquisition_outputs(tmp_path, cases, "second"),
    ]
    before = {
        raw.with_suffix(suffix): raw.with_suffix(suffix).read_bytes()
        for raw in raw_files
        for suffix in (".pin", ".pepXML")
    }
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        protein_assignments.normalize_native_outputs(
            parameters,
            adapter,
            java.parent.parent,
            tmp_path,
            raw_files=raw_files,
            inventory_workers=2,
            inventory_heap_gb=2,
            inventory_native_threads=1,
        )
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert not (tmp_path / "NATIVE_ASSIGNMENTS.json").exists()
    assert not (tmp_path / "native_assignment_inventory.jsonl").exists()
