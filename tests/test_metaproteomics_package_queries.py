"""Behavioral regressions for factored package-query ownership."""

import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from outputs import anchor_mapping_runner as runner


@pytest.fixture
def database(tmp_path: Path):
    db = queries._create_database(tmp_path / "mapping.sqlite")
    try:
        yield db
    finally:
        db.close()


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


def _bind_file(db, path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    identity = runner.identity(path)
    with db:
        return db.execute(
            "INSERT INTO evidence_files(path,sha256,size,mtime_ns) VALUES(?,?,?,?)",
            tuple(identity[key] for key in ("path", "sha256", "size", "mtime_ns")),
        ).lastrowid


def _sequence_owners(db, sequence):
    return {
        row[0]
        for row in db.execute(
            """
        SELECT o.spectrum FROM owners o JOIN norm_queries n ON o.norm=n.norm
            JOIN queries q USING(query_id) WHERE q.kind='sequence' AND q.value=?
        UNION
        SELECT o.spectrum FROM owners o JOIN form_queries f ON o.form_id=f.form_id
            JOIN queries q USING(query_id) WHERE q.kind='sequence' AND q.value=?
        """,
            (sequence, sequence),
        )
    }


def test_different_bags_and_absolute_evidence_rows_survive_reordered_batches(database, alphabet, tmp_path):
    rows = [
        _row(1, "PEPTLDEK", "PEPT[DL]EK"),
        _row(2, "PEPTIDEK", "PE[IPT]DEK", source="appended"),
        _row(3, "PEPTIDEK", "[DEEIKPPT]"),
        _row(4, "PEPTIDEK"),
        _row(5, "PEPTIDEK", "PEPT[ID]EK", source="appended"),
    ]
    first = _bind_file(database, tmp_path / "first.parquet", rows[:2])
    second = _bind_file(database, tmp_path / "second.parquet", rows[2:])
    queries._ingest_rows(database, second, [(2, rows[4]), (0, rows[2])], alphabet)
    queries._ingest_rows(database, first, [(1, rows[1]), (0, rows[0])], alphabet)
    queries._ingest_rows(database, second, [(1, rows[3])], alphabet)

    bag_owners = list(
        database.execute("""SELECT o.spectrum,q.value,o.bag_status,q.searchable
        FROM owners o LEFT JOIN queries q ON o.bag_query_id=q.query_id ORDER BY o.spectrum""")
    )
    assert bag_owners == [
        ("run.1.1.2", "PEPT[DI]EK", "searchable", 1),
        ("run.2.2.2", "PE[IPT]DEK", "searchable", 1),
        ("run.3.3.2", "[DEEIKPPT]", "unsearchable", 0),
        ("run.4.4.2", None, "not_applicable", None),
        ("run.5.5.2", "PEPT[DI]EK", "searchable", 1),
    ]
    for spectrum, path, index in database.execute("""SELECT o.spectrum,f.path,o.evidence_row
            FROM owners o JOIN evidence_files f ON o.evidence_file_id=f.file_id"""):
        original = pq.read_table(path).slice(index, 1).to_pylist()[0]
        assert original == next(row for row in rows if row["spectrum"] == spectrum)


def test_shared_variant_retains_all_norm_owners_even_with_an_exact_owner(database, alphabet, tmp_path):
    rows = [_row(1, "NAG"), _row(2, "GGQ", source="appended"), _row(3, "GGAG")]
    file_id = _bind_file(database, tmp_path / "evidence.parquet", rows)
    queries._ingest_rows(database, file_id, list(enumerate(rows)), alphabet)
    queries._generate_queries(database, queries._Progress(60))

    assert _sequence_owners(database, "GGAG") == {"run.1.1.2", "run.2.2.2", "run.3.3.2"}
    assert set(
        database.execute("""SELECT n.norm,n.mode FROM norm_queries n JOIN queries q USING(query_id)
                                  WHERE q.kind='sequence' AND q.value='GGAG'""")
    ) == {("NAG", "mass_swap"), ("GGQ", "mass_swap"), ("GGAG", "exact")}


def test_cam_variants_belong_only_to_their_modified_forms(database, alphabet, tmp_path):
    rows = [
        _row(1, "ACMK"),
        _row(2, "ACMK", mods="Carbamidomethyl@C", mod_sites="2"),
        _row(3, "ACMK", source="appended", mods="Carbamidomethyl@C;Oxidation@M", mod_sites="2;3"),
    ]
    file_id = _bind_file(database, tmp_path / "evidence.parquet", rows)
    queries._ingest_rows(database, file_id, list(enumerate(rows)), alphabet)
    queries._generate_queries(database, queries._Progress(60))

    assert _sequence_owners(database, "ACGMK") == {"run.2.2.2", "run.3.3.2"}
    assert _sequence_owners(database, "AGCMK") == {"run.2.2.2", "run.3.3.2"}
    assert _sequence_owners(database, "ACMK") == {"run.1.1.2", "run.2.2.2", "run.3.3.2"}


def test_duplicate_owner_is_rejected_instead_of_replacing_an_observation(database, alphabet, tmp_path):
    original = _row(1, "PEPTIDEK", "PEPT[DI]EK")
    replacement = _row(1, "PEPTIDEK", "PE[IPT]DEK", source="appended")
    file_id = _bind_file(database, tmp_path / "evidence.parquet", [original, replacement])
    queries._ingest_rows(database, file_id, [(0, original)], alphabet)
    with pytest.raises(sqlite3.IntegrityError):
        queries._ingest_rows(database, file_id, [(1, replacement)], alphabet)
    assert database.execute("""SELECT o.source,o.evidence_row,q.value FROM owners o
        JOIN queries q ON o.bag_query_id=q.query_id""").fetchall() == [("catalogue", 0, "PEPT[DI]EK")]


def test_empty_bag_and_truncated_modification_list_are_rejected(database, alphabet, tmp_path):
    empty = _row(1, "ACMK", pattern="")
    truncated = _row(2, "ACMK", mods="Carbamidomethyl@C;Oxidation@M", mod_sites="2")
    file_id = _bind_file(database, tmp_path / "evidence.parquet", [empty, truncated])
    with pytest.raises(ValueError):
        queries._ingest_rows(database, file_id, [(0, empty)], alphabet)
    with pytest.raises(ValueError):
        queries._ingest_rows(database, file_id, [(1, truncated)], alphabet)
    assert database.execute("SELECT count(*) FROM owners").fetchone()[0] == 0
