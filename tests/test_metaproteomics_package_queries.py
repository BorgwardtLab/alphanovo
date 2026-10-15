"""Behavioral regressions for file-based package-query ownership."""

import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from outputs import anchor_mapping_runner as runner


@pytest.mark.parametrize("initial", ["checked", "remember"])
@pytest.mark.parametrize("final", ["checked", "remember", "unchanged"])
def test_preparation_identity_guard_detects_restored_mtime_mutation(tmp_path, initial, final):
    path = tmp_path / "input.parquet"
    path.write_bytes(b"original input")
    record = runner.identity(path)
    checks = queries._Identities()
    getattr(checks, initial)(record)
    time.sleep(0.01)
    path.write_bytes(b"modified input")
    os.utime(path, ns=(record["mtime_ns"], record["mtime_ns"]))
    with pytest.raises(ValueError, match="changed after validation"):
        checks.unchanged() if final == "unchanged" else getattr(checks, final)(record)


def test_preparation_identity_guard_detects_inode_replacement(tmp_path):
    path = tmp_path / "producer.py"
    path.write_bytes(b"original input")
    record = runner.identity(path)
    checks = queries._Identities()
    checks.remember(record)
    replacement = tmp_path / "replacement.py"
    replacement.write_bytes(b"modified input")
    os.utime(replacement, ns=(record["mtime_ns"], record["mtime_ns"]))
    os.replace(replacement, path)
    with pytest.raises(ValueError, match="changed after validation"):
        checks.unchanged()


def test_preparation_identity_guard_detects_mutation_during_hash(tmp_path, monkeypatch):
    path = tmp_path / "input.parquet"
    path.write_bytes(b"original input")
    record = runner.identity(path)
    original = runner.check_identity

    def mutate_after_hash(record, *, digest=False):
        result = original(record, digest=digest)
        if digest:
            time.sleep(0.01)
            result.write_bytes(b"modified input")
            os.utime(result, ns=(record["mtime_ns"], record["mtime_ns"]))
        return result

    monkeypatch.setattr(runner, "check_identity", mutate_after_hash)
    with pytest.raises(ValueError, match="changed during validation"):
        queries._Identities().checked(record)


@pytest.fixture
def graph(tmp_path: Path):
    with queries.GraphBuilder(tmp_path / "graph") as builder:
        yield builder


@pytest.fixture(scope="module")
def alphabet():
    return Alphabet()


def _row(scan, sequence, pattern=None, source="catalogue", mods="", mod_sites=""):
    return {
        "sample": "run",
        "spectrum": f"run.{scan}.{scan}.2",
        "source": source,
        "sequence": sequence,
        "norm": normalize_peptide_sequence(sequence),
        "mods": mods,
        "mod_sites": mod_sites,
        "pattern": normalize_peptide_sequence(sequence) if pattern is None else pattern,
        "observed_neutral_mass": 900.0 + scan,
    }


def _bind_file(graph, path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    return graph.add_file(runner.identity(path))


def _rows(graph, name):
    return pq.read_table(graph.output / f"{name}.parquet").to_pylist()


def _sequence_owners(graph, sequence):
    ids = {row["query_id"] for row in _rows(graph, "queries") if row["kind"] == "sequence" and row["value"] == sequence}
    norms = {row["norm"] for row in _rows(graph, "norm_queries") if row["query_id"] in ids}
    forms = {row["form_id"] for row in _rows(graph, "form_queries") if row["query_id"] in ids}
    return {row["spectrum"] for row in _rows(graph, "owners") if row["norm"] in norms or row["form_id"] in forms}


def test_different_bags_and_absolute_evidence_rows_survive_reordered_batches(graph, alphabet, tmp_path):
    rows = [
        _row(1, "PEPTLDEK", "PEPT[DL]EK"),
        _row(2, "PEPTIDEK", "PE[IPT]DEK", source="appended"),
        _row(3, "PEPTIDEK", "[DEEIKPPT]"),
        _row(4, "PEPTIDEK"),
        _row(5, "PEPTIDEK", "PEPT[ID]EK", source="appended"),
    ]
    first = _bind_file(graph, tmp_path / "first.parquet", rows[:2])
    second = _bind_file(graph, tmp_path / "second.parquet", rows[2:])
    graph.ingest(second, [(2, rows[4]), (0, rows[2])], alphabet)
    graph.ingest(first, [(1, rows[1]), (0, rows[0])], alphabet)
    graph.ingest(second, [(1, rows[3])], alphabet)
    graph.finish(queries._Progress(60))
    query_rows = {row["query_id"]: row for row in _rows(graph, "queries")}
    actual = []
    for row in _rows(graph, "owners"):
        query = query_rows.get(row["bag_query_id"])
        actual.append(
            (
                row["spectrum"],
                query["value"] if query else None,
                row["bag_status"],
                query["searchable"] if query else None,
            )
        )
    assert actual == [
        ("run.1.1.2", "PEPT[DI]EK", "searchable", True),
        ("run.2.2.2", "PE[IPT]DEK", "searchable", True),
        ("run.3.3.2", "[DEEIKPPT]", "unsearchable", False),
        ("run.4.4.2", None, "not_applicable", None),
        ("run.5.5.2", "PEPT[DI]EK", "searchable", True),
    ]
    evidence = {row["file_id"]: row for row in _rows(graph, "evidence_files")}
    for row in _rows(graph, "owners"):
        original = pq.read_table(evidence[row["evidence_file_id"]]["path"]).slice(row["evidence_row"], 1).to_pylist()[0]
        assert original == next(item for item in rows if item["spectrum"] == row["spectrum"])


def test_shared_variant_retains_all_norm_owners_even_with_an_exact_owner(graph, alphabet, tmp_path):
    rows = [_row(1, "NAG"), _row(2, "GGQ", source="appended"), _row(3, "GGAG")]
    file_id = _bind_file(graph, tmp_path / "evidence.parquet", rows)
    graph.ingest(file_id, enumerate(rows), alphabet)
    graph.finish(queries._Progress(60))
    assert _sequence_owners(graph, "GGAG") == {"run.1.1.2", "run.2.2.2", "run.3.3.2"}
    query_id = next(
        row["query_id"] for row in _rows(graph, "queries") if row["kind"] == "sequence" and row["value"] == "GGAG"
    )
    assert {(row["norm"], row["mode"]) for row in _rows(graph, "norm_queries") if row["query_id"] == query_id} == {
        ("NAG", "mass_swap"),
        ("GGQ", "mass_swap"),
        ("GGAG", "exact"),
    }


def test_cam_variants_belong_only_to_their_modified_forms(graph, alphabet, tmp_path):
    rows = [
        _row(1, "ACMK"),
        _row(2, "ACMK", mods="Carbamidomethyl@C", mod_sites="2"),
        _row(3, "ACMK", source="appended", mods="Carbamidomethyl@C;Oxidation@M", mod_sites="2;3"),
    ]
    file_id = _bind_file(graph, tmp_path / "evidence.parquet", rows)
    graph.ingest(file_id, enumerate(rows), alphabet)
    graph.finish(queries._Progress(60))
    assert _sequence_owners(graph, "ACGMK") == {"run.2.2.2", "run.3.3.2"}
    assert _sequence_owners(graph, "AGCMK") == {"run.2.2.2", "run.3.3.2"}
    assert _sequence_owners(graph, "ACMK") == {"run.1.1.2", "run.2.2.2", "run.3.3.2"}


def test_duplicate_owner_is_rejected_instead_of_replacing_an_observation(graph, alphabet, tmp_path):
    rows = [_row(1, "PEPTIDEK", "PEPT[DI]EK"), _row(1, "PEPTIDEK", "PE[IPT]DEK", source="appended")]
    file_id = _bind_file(graph, tmp_path / "evidence.parquet", rows)
    graph.ingest(file_id, enumerate(rows), alphabet)
    with pytest.raises(ValueError, match="Duplicate spectrum owner"):
        graph.finish(queries._Progress(60))
    assert not (graph.output / "owners.parquet").exists()


def test_empty_bag_and_truncated_modification_list_are_rejected(graph, alphabet, tmp_path):
    rows = [_row(1, "ACMK", pattern=""), _row(2, "ACMK", mods="Carbamidomethyl@C;Oxidation@M", mod_sites="2")]
    file_id = _bind_file(graph, tmp_path / "evidence.parquet", rows)
    for index, row in enumerate(rows):
        with pytest.raises(ValueError):
            graph.ingest(file_id, [(index, row)], alphabet)
