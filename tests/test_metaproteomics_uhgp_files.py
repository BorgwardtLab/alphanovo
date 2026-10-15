"""UHGP joins retain complete original-member and owner-window evidence."""

import csv
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import uhgp100_gtdb_reduce as gtdb
from experiments.metaproteomics_explorations import uhgp_clustering_links as links
from experiments.metaproteomics_explorations import uhgp_clustering_population as population
from experiments.metaproteomics_explorations.pattern_mass import PatternMassIndex


@pytest.fixture
def prepared_uhgp(tmp_path: Path) -> dict:
    root = tmp_path / "prepared"
    root.mkdir()
    schemas = {
        "patterns": pa.schema([("pattern_id", pa.int64()), ("status", pa.string())]),
        "owners": pa.schema(
            [
                ("owner_id", pa.int64()),
                ("sample", pa.string()),
                ("source", pa.string()),
                ("norm", pa.string()),
                ("pattern_id", pa.int64()),
                ("evidence_complete", pa.bool_()),
                ("status", pa.string()),
            ]
        ),
        "windows": pa.schema([(name, pa.int64()) for name in ("owner_id", "pattern_id", "low", "high")]),
        "population": pa.schema([(name, pa.string()) for name in ("sample", "norm", "source")]),
        "evidence_scope": pa.schema([("sample", pa.string()), ("source", pa.string()), ("complete", pa.bool_())]),
    }
    owners = [
        (0, "a", "catalogue", "SHARED", 0, True, "complete"),
        (1, "b", "appended", "SHARED", 0, True, "complete"),
        (2, "c", "appended", "CONFLICT", 1, True, "complete"),
        (3, "c", "appended", "UNSEEDED", 2, True, "complete"),
        (4, "c", "appended", "INVALID", 3, True, "complete"),
        (5, "c", "appended", "ABSENT", 4, True, "complete"),
    ]
    values = {
        "patterns": [(i, "no_seed" if i == 2 else "ready") for i in range(5)],
        "owners": owners,
        "windows": [(i, p, m, m + 10) for i, p, m in ((0, 0, 100), (1, 0, 200), (2, 1, 300), (4, 3, 400), (5, 4, 500))],
        "population": [(row[1], row[3], row[2]) for row in owners] + [("d", "MISSING", "appended")],
        "evidence_scope": [
            ("a", "catalogue", True),
            ("b", "appended", True),
            ("c", "appended", True),
            ("d", "appended", True),
        ],
    }
    identities = {}
    for name, schema in schemas.items():
        path = root / f"{name}.parquet"
        pq.write_table(
            pa.Table.from_pylist([dict(zip(schema.names, row, strict=True)) for row in values[name]], schema=schema),
            path,
        )
        identities[path.name] = gtdb.runner.identity(path)
    return {"files": identities, "owners": 6, "population": {"peptide_count": 6}}


def _write_hits(path: Path, witnesses: list[tuple[int, int, str]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(gtdb.runner.HIT_HEADER)
        for pattern, mass, protein in witnesses:
            writer.writerow([pattern, 0, mass, protein, 0, 8, 0, 0, 1])


def test_gtdb_preserves_owner_windows_and_unresolved_evidence(prepared_uhgp: Path, tmp_path: Path) -> None:
    hit_path = tmp_path / "hits.tsv"
    _write_hits(
        hit_path,
        [
            (0, 105, "MGYG1_1"),
            (0, 205, "MGYG3_1"),
            (0, 999, "MGYG9_1"),
            (1, 305, "MGYG2_1"),
            (3, 405, "invalid_protein"),
            (0, 105, "MGYG1_2"),
        ],
    )
    metadata = tmp_path / "metadata.tsv"
    lineage = "d__Bacteria;p__P;c__C;o__O;f__F;g__G;s__S"
    metadata.write_text(
        "Genome\tLineage\n"
        f"MGYG1\t{lineage}\nMGYG3\t{lineage.replace('p__P', 'p__Q')}\n"
        f"MGYG2\t{lineage}\nMGYG2\t{lineage.replace('s__S', 's__T')}\n"
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    counts = gtdb._reduce_files(
        {"shards": [{"path": str(hit_path)}]}, prepared_uhgp, metadata, tmp_path, (scratch, 1024**2)
    )
    owners = pd.read_parquet(tmp_path / "owner_gtdb_lca.parquet").set_index("owner_id")
    assert owners.loc[0, "all_hit_gtdb_lineage"] == lineage
    assert owners.loc[1, "gtdb_phylum"] == "p__Q"
    assert owners.loc[0, "hit_genome_count"] == 1
    assert owners.loc[2, "status"] == "unresolved_missing_metadata"
    assert owners.loc[4, "status"] == "unresolved_missing_metadata"
    assert owners.loc[3, "status"] == "no_seed"
    assert owners.loc[5, "status"] == "complete_no_hit"
    peptides = pd.read_parquet(tmp_path / "peptide_gtdb_lca.parquet").set_index("norm")
    assert peptides.loc["SHARED", "all_hit_gtdb_lineage"] == "d__Bacteria"
    assert peptides.loc["SHARED", "gtdb_lca_rank"] == "domain"
    assert peptides.loc["SHARED", "catalogue"]
    assert peptides.loc["SHARED", "appended"]
    assert peptides.loc["MISSING", "status"] == "incomplete_evidence"
    assert not peptides.loc["MISSING", "taxonomy_complete"]
    assert counts["owner"]["unresolved_missing_metadata"] == 2
    assert pq.read_schema(tmp_path / "peptide_gtdb_lca.parquet").field("taxonomy_complete").type == pa.bool_()


@pytest.mark.parametrize("witness", [(8, 100, "MGYG1_1"), (2, 100, "MGYG1_1"), (0, 0, "MGYG1_1")])
def test_gtdb_rejects_unknown_unseeded_and_invalid_hits(prepared_uhgp: Path, tmp_path: Path, witness) -> None:
    hit_path = tmp_path / "hits.tsv"
    _write_hits(hit_path, [witness])
    ready = gtdb._ready_patterns(Path(prepared_uhgp["files"]["patterns.parquet"]["path"]), tmp_path / "ready.npy")
    with pytest.raises(ValueError, match=r"Invalid|unknown/unseeded"):
        list(gtdb._hit_batches({"shards": [{"path": str(hit_path)}]}, ready))


@pytest.mark.parametrize("cached", [True, False])
def test_release_membership_join_retains_distinct_originals_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cached: bool
) -> None:
    if not cached:
        monkeypatch.setattr(links, "_membership_lookup", lambda *_args: None)
    eligible, hits = tmp_path / "eligible.parquet", tmp_path / "hits.parquet"
    pd.DataFrame({"norm": ["N"]}).to_parquet(eligible, index=False)
    pd.DataFrame({"norm": ["N"] * 4 + ["EXCLUDED"], "protein_id": ["u1", "u2", "u3", "u4", None]}).to_parquet(
        hits, index=False
    )
    membership100, membership90 = tmp_path / "uhgp100.tsv", tmp_path / "uhgp90.tsv"
    membership100.write_text("u1\tu1\nu1\ta\nu1\ta\nu2\tu2\nu2\tb\nu3\tc\nu3\tc\n")
    membership90.write_text("r1\tu1\nr2\ta\nr3\ta\nr3\ta\nr4\tu2\nr5\tc\n")
    audits = [{"membership_path": str(path)} for path in (membership90, membership100)]
    count = links._join_membership_tables(
        audits=audits, eligible=eligible, hits=hits, output=tmp_path, memory_bytes=1024**2
    )
    assert count["queries"] == 4
    coverage = pd.read_parquet(tmp_path / "coverage.parquet").set_index("member_id")
    assert coverage.loc["u1", "status"] == "complete"
    assert coverage.loc["u1", "original_members"] == 2
    assert coverage.loc["u1", "representative_links"] == 3
    assert coverage.loc["u2", "status"] == "incomplete_original_member_join"
    assert coverage.loc["u3", "status"] == "missing_uhgp100_self_membership"
    assert coverage.loc["u4", "status"] == "missing_uhgp100_membership"
    conflicts = pd.read_parquet(tmp_path / "conflicts.parquet")
    assert conflicts.to_dict("records") == [{"original_member_id": "a", "representative_count": 2}]
    assert len(pd.read_parquet(tmp_path / "links.parquet")) == 5


def test_empty_membership_queries_export_typed_empty_tables(tmp_path: Path) -> None:
    eligible, hits = tmp_path / "eligible.parquet", tmp_path / "hits.parquet"
    pq.write_table(pa.Table.from_arrays([pa.array([], type=pa.string())], names=["norm"]), eligible)
    pd.DataFrame({"norm": ["N"], "protein_id": ["u1"]}).to_parquet(hits, index=False)
    membership = tmp_path / "membership.tsv"
    membership.write_text("u1\tu1\n")
    count = links._join_membership_tables(
        audits=[{"membership_path": str(membership)}] * 2,
        eligible=eligible,
        hits=hits,
        output=tmp_path,
        memory_bytes=1024**2,
    )
    assert count["queries"] == 0
    assert pq.read_table(tmp_path / "links.parquet").num_rows == 0
    assert pq.read_schema(tmp_path / "coverage.parquet").field("original_members").type == pa.int64()


def test_native_range_index_preserves_closed_boundaries_and_all_duplicate_witnesses(tmp_path: Path) -> None:
    schema = pa.schema([("pattern_id", pa.int64()), ("mass", pa.int64()), ("taxid", pa.int64())])
    path = tmp_path / "hits.parquet"
    rows = [(0, 100, 1), (0, 100, 2), (0, 105, 3), (0, 110, 4), (1, 100, 5)]
    pq.write_table(
        pa.Table.from_pylist([dict(zip(schema.names, row, strict=True)) for row in rows], schema=schema),
        path,
        row_group_size=2,
    )
    relation = files.Relation((path,), schema, ("pattern_id", "mass"), len(rows))
    index = PatternMassIndex(relation, tmp_path, 1024**2)
    try:
        selected = [row for batch in index.batches(0, 100, 110) for row in batch.to_pylist()]
        assert [(row["mass"], row["taxid"]) for row in selected] == [(100, 1), (100, 2), (105, 3), (110, 4)]
        assert not list(index.batches(0, 101, 104))
        assert [row["taxid"] for batch in index.batches(1, 100, 100) for row in batch.to_pylist()] == [5]
    finally:
        index.close()


@pytest.mark.parametrize("rows", [[(0, 100), (0, 90)], [(0, 100), (1, 10), (0, 999)]])
def test_native_range_index_rejects_unsorted_keys_even_when_relation_claims_sorted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[tuple[int, int]]
) -> None:
    schema = pa.schema([("pattern_id", pa.int64()), ("mass", pa.int64())])
    path = tmp_path / "unsorted.parquet"
    pq.write_table(
        pa.Table.from_pylist([dict(zip(schema.names, row, strict=True)) for row in rows], schema=schema), path
    )
    scan_batches = files.scan_batches
    monkeypatch.setattr(
        files, "scan_batches", lambda relation, *, columns: scan_batches(relation, columns=columns, batch_size=2)
    )
    relation = files.Relation((path,), schema, ("pattern_id", "mass"), len(rows))
    with pytest.raises(ValueError, match="not globally sorted"):
        PatternMassIndex(relation, tmp_path, 1024**2)
    assert not list(tmp_path.glob("pattern-mass-*"))


@pytest.mark.parametrize("qualifying", [False, True])
def test_uhgp_peptide_support_requires_qualifying_psm_and_retains_zero_count_runs(
    tmp_path: Path, *, qualifying: bool
) -> None:
    psm, peptide = tmp_path / "psm.tsv", tmp_path / "peptide.tsv"
    psm.write_text(
        "Spectrum\tPeptide\tModified Peptide\tCharge\tProtein\tProbability\tMapped Proteins\n"
        "r.1.1.2\tLOWPEPK\t\t2\tref\t0.98\t\n" + ("r.2.2.2\tPEPTLDEK\t\t2\tref\t0.99\t\n" if qualifying else "")
    )
    peptide.write_text("Peptide\tProtein\tProbability\nLOWPEPK\tref\t1\nPEPTLDEK\tref\t1\n")
    outputs = {
        "observations": population.OBS_SCHEMA,
        "assignments": population.ASSIGN_SCHEMA,
        "reports": population.REPORT_SCHEMA,
    }
    census = {}
    with (
        pq.ParquetWriter(tmp_path / "observations.parquet", outputs["observations"]) as observations,
        pq.ParquetWriter(tmp_path / "assignments.parquet", outputs["assignments"]) as assignments,
        pq.ParquetWriter(tmp_path / "reports.parquet", outputs["reports"]) as reports,
    ):
        counts = population._census(
            "AN-",
            {"psm": {"path": str(psm)}, "peptide": {"path": str(peptide)}},
            {"r"},
            {},
            census,
            observations,
            assignments,
            reports,
        )
    assert counts["accepted_psms_by_run"] == {"r": int(qualifying)}
    assert counts["accepted_literal_sequences"] == int(qualifying)
    assert set(census) == ({"PEPTIDEK"} if qualifying else set())
    assert pq.read_table(tmp_path / "reports.parquet")["supporting_target_psm"].to_pylist() == [False, qualifying]
