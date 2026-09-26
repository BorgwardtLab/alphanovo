"""Consumer-level regressions for conservative depth-two reference attribution."""

from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations.isobaric_taxonomy import (
    RANKS,
    ReferenceFiles,
    _read_fasta_partition,
    merge_partitions,
    scan_peptides,
)


@pytest.fixture
def references(tmp_path: Path) -> ReferenceFiles:
    uniref = tmp_path / "uniref.faa"
    uhgp = tmp_path / "uhgp.faa"
    nodes = tmp_path / "nodes.dmp"
    names = tmp_path / "names.dmp"
    uniref.write_text("")
    uhgp.write_text("")
    # Class is deliberately absent. Distinct species deliberately share a name.
    taxa = [
        (1, 1, "no rank", "root"),
        (2, 1, "superkingdom", "Bacteria"),
        (3, 2, "phylum", "Test phylum"),
        (4, 3, "order", "Test order"),
        (5, 4, "family", "Test family"),
        (10, 5, "genus", "Test genus"),
        (11, 10, "species", "Homonymous species"),
        (12, 10, "species", "Homonymous species"),
        (13, 999, "species", "Orphan species"),
        (14, 15, "species", "Cyclic species"),
        (15, 14, "no rank", "Cycle ancestor"),
    ]
    nodes.write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank, _ in taxa))
    names.write_text("".join(f"{taxid}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for taxid, _, _, name in taxa))
    return ReferenceFiles(uniref, uhgp, nodes, names)


def test_depth_two_species_widens_exact_hit_lca(references: ReferenceFiles) -> None:
    uniref, uhgp, _, _ = references
    # N -> GG at two independent sites requires depth two, not precursor-only mass.
    uniref.write_text(
        ">UniRef100_exact TaxID=11 RepID=representative\nWNNW\n>UniRef100_second TaxID=12 RepID=another\nWGGGGW\n"
    )
    uhgp.write_text(">UHGP-no-taxonomy\nWNGGW\n")
    row = scan_peptides(["WNNW"], references).iloc[0]
    assert row["taxid"] == 10
    assert row["genus_taxid"] == 10
    assert pd.isna(row["species"])
    assert pd.isna(row["species_taxid"])
    assert row["domain"] == "Bacteria"
    assert row["uniref_depth"] == 0
    assert row["uhgp90_depth"] == 1
    assert not row["taxonomy_incomplete"]


def test_shared_variants_preserve_owners_across_batch_and_reference_order(
    references: ReferenceFiles,
) -> None:
    uniref, uhgp, _, _ = references
    entries = [
        ">UniRef100_a TaxID=11\nWNNW\n",
        ">UniRef100_b TaxID=12\nWGGGGW\n",
        ">UniRef100_repeat TaxID=11\nWNNWWNNW\n",
    ]
    uniref.write_text("".join(entries))
    uhgp.write_text(">UHGP\nWGGGGW\n")
    queries = ["WNNW", "WGGGGW", "CCCCCC"]
    together = scan_peptides(queries, references).sort_values("norm").reset_index(drop=True)
    uniref.write_text("".join(reversed(entries)))
    separate = pd.concat([scan_peptides([query], references) for query in reversed(queries)], ignore_index=True)
    separate = separate.sort_values("norm").reset_index(drop=True)
    pd.testing.assert_frame_equal(together, separate)
    rows = together.set_index("norm")
    assert rows.loc[["WNNW", "WGGGGW"], "taxid"].tolist() == [10, 10]
    assert rows.loc[["WNNW", "WGGGGW"], "uhgp90_depth"].tolist() == [2, 0]
    assert not rows.loc["CCCCCC", "uniref_hit"]
    assert not rows.loc["CCCCCC", "uhgp90_hit"]
    assert rows.loc["CCCCCC", "taxid"] == 0
    assert rows.loc["CCCCCC", RANKS].isna().all()
    assert pd.isna(rows.loc["CCCCCC", "uniref_depth"])
    assert pd.isna(rows.loc["CCCCCC", "uhgp90_depth"])
    assert not rows.loc["CCCCCC", "taxonomy_incomplete"]


@pytest.mark.parametrize("unknown_taxid", [999, 13, 14])
def test_unknown_or_broken_taxonomy_irreversibly_invalidates_all_ranks(
    references: ReferenceFiles, unknown_taxid: int
) -> None:
    uniref, _, _, _ = references
    known = ">UniRef100_known TaxID=11\nWNNW\n"
    unknown = f">UniRef100_unknown TaxID={unknown_taxid}\nWGGGGW\n"
    uniref.write_text(known + unknown + known)
    row = scan_peptides(["WNNW"], references).iloc[0]
    assert row["uniref_hit"]
    assert row["uniref_depth"] == 0
    assert row["taxid"] == 0
    assert row["taxonomy_incomplete"]
    assert row[RANKS].isna().all()
    assert row[[f"{rank}_taxid" for rank in RANKS]].isna().all()
    uniref.write_text(unknown + known)
    pd.testing.assert_series_equal(row, scan_peptides(["WNNW"], references).iloc[0])


def test_missing_intermediate_rank_keeps_species_and_il_queries_collapse(
    references: ReferenceFiles,
) -> None:
    uniref, uhgp, _, _ = references
    uniref.write_text(">UniRef100_cluster Tax=Not the representative TaxID=11 RepID=other\nPI\nIW\n")
    uhgp.write_text(">UHGP-without-NCBI-id\nPL\nLW\n")
    rows = scan_peptides([" pllW ", "PIIW", "CCCCCC"], references)
    assert rows["norm"].tolist() == ["PIIW", "CCCCCC"]
    row = rows.iloc[0]
    assert row["taxid"] == 11
    assert row["species_taxid"] == 11
    assert row["species"] == "Homonymous species"
    assert pd.isna(row["class"])
    assert row["order"] == "Test order"
    assert row["uniref_hit"]
    assert row["uhgp90_hit"]
    assert row["uniref_depth"] == row["uhgp90_depth"] == 0
    assert not row["taxonomy_incomplete"]


def test_missing_scientific_rank_name_is_not_silently_ignored(
    references: ReferenceFiles,
) -> None:
    uniref, _, _, names = references
    uniref.write_text(">UniRef100_known TaxID=11\nWNNW\n>UniRef100_unnamed TaxID=12\nWGGGGW\n")
    names.write_text(
        "".join(line for line in names.read_text().splitlines(keepends=True) if not line.startswith("12\t"))
    )
    row = scan_peptides(["WNNW"], references).iloc[0]
    assert row["taxid"] == 0
    assert row["taxonomy_incomplete"]
    assert row[RANKS].isna().all()


@pytest.mark.parametrize("token", ["", "TaxID=abc", "TaxID=0", "TaxID=11oops", "TaxID=11 TaxID=12"])
def test_malformed_matching_header_raises(references: ReferenceFiles, token: str) -> None:
    uniref, _, _, _ = references
    uniref.write_text(f">UniRef100_bad {token}\nWNNW\n")
    with pytest.raises(ValueError, match="Matching UniRef header"):
        scan_peptides(["WNNW"], references)


def test_empty_batch_retains_schema_and_empty_sequence_is_rejected(
    references: ReferenceFiles,
) -> None:
    empty = scan_peptides([], references)
    assert empty.empty
    assert all(str(empty[column].dtype) == "Int64" for column in ["uniref_depth", "uhgp90_depth", "species_taxid"])
    assert all(str(empty[column].dtype) == "bool" for column in ["uniref_hit", "uhgp90_hit", "taxonomy_incomplete"])
    with pytest.raises(ValueError, match="empty sequence"):
        scan_peptides(["  "], references)


@pytest.mark.parametrize("partition_count", [2, 7, 31])
def test_reference_partitions_equal_full_scan(references: ReferenceFiles, partition_count: int) -> None:
    uniref, uhgp, nodes, names = references
    uniref.write_text(
        ">UniRef100_exact µ-organism TaxID=11\nWN\nNW\n"
        ">UniRef100_deeper TaxID=12\nWG\nGGGW\n"
        ">UniRef100_il TaxID=11\nPL\nLW",
        encoding="utf-8",
    )
    uhgp.write_text(">UHGP-one\nWN\nGGW\n>UHGP-il\nPI\nIW\n>UHGP-only\nYYYYYY\n")
    queries = ["WNNW", "WGGGGW", " pllW ", "PIIW", "CCCCCC", "YYYYYY"]
    full = scan_peptides(queries, references)
    parts = [
        scan_peptides(queries, references, reference_partition=index, reference_partitions=partition_count)
        for index in range(partition_count)
    ]
    pd.testing.assert_frame_equal(merge_partitions(parts, nodes, names), full)
    pd.testing.assert_frame_equal(merge_partitions(list(reversed(parts)), nodes, names), full)
    rows = full.set_index("norm")
    assert rows.loc["WNNW", "taxid"] == 10
    assert rows.loc["WNNW", "uniref_depth"] == 0
    assert rows.loc["WNNW", "uhgp90_depth"] == 1
    assert rows.loc["PIIW", "species_taxid"] == 11
    assert not rows.loc["YYYYYY", "uniref_hit"]
    assert rows.loc["YYYYYY", "uhgp90_hit"]
    assert not rows.loc["CCCCCC", ["uniref_hit", "uhgp90_hit"]].any()
    if partition_count > 3:
        neutral = [part for part in parts if not part[["uniref_hit", "uhgp90_hit"]].any().any()]
        assert neutral
        for part in neutral:
            assert part["norm"].tolist() == full["norm"].tolist()
            assert (part["taxid"] == 0).all()
            assert not part["taxonomy_incomplete"].any()
            assert part[["uniref_depth", "uhgp90_depth", *RANKS]].isna().all().all()


def test_every_byte_boundary_owns_each_complete_fasta_record_once(
    references: ReferenceFiles,
) -> None:
    uniref, _, _, _ = references
    raw = (
        ">UniRef100_µ TaxID=11\r\nWN\r\nNW\r\n"
        ">UniRef100_β TaxID=12\r\nWG\r\nGGGW\r\n"
        ">UniRef100_last TaxID=11\r\nPI\r\nIW"
    ).encode()
    uniref.write_bytes(raw)
    expected = [
        ("UniRef100_µ TaxID=11", "WNNW"),
        ("UniRef100_β TaxID=12", "WGGGGW"),
        ("UniRef100_last TaxID=11", "PIIW"),
    ]
    # One byte per range exercises header starts, UTF-8 continuation bytes,
    # CRLF splits, and every sequence-line boundary without duplicate records.
    for partition_count in (1, len(raw), 2 * len(raw)):
        records = [
            record
            for index in range(partition_count)
            for record in _read_fasta_partition(uniref, index, partition_count)
        ]
        assert records == expected


@pytest.mark.parametrize("unknown_taxid", [999, 13, 14])
def test_unknown_hit_in_another_partition_invalidates_known_taxonomy(
    references: ReferenceFiles, unknown_taxid: int
) -> None:
    uniref, _, nodes, names = references
    uniref.write_text(f">UniRef100_known TaxID=11\nWNNW\n>UniRef100_unknown TaxID={unknown_taxid}\nWGGGGW\n")
    parts = [
        scan_peptides(["WNNW"], references, reference_partition=index, reference_partitions=4) for index in range(4)
    ]
    assert any(part.iloc[0]["taxid"] == 11 for part in parts)
    assert any(part.iloc[0]["taxonomy_incomplete"] for part in parts)
    full = scan_peptides(["WNNW"], references)
    for order in (parts, list(reversed(parts))):
        merged = merge_partitions(order, nodes, names)
        pd.testing.assert_frame_equal(merged, full)
        assert merged.iloc[0]["taxonomy_incomplete"]
        assert merged.iloc[0]["taxid"] == 0
        assert merged.iloc[0]["uniref_depth"] == 0
        assert merged[RANKS + [f"{rank}_taxid" for rank in RANKS]].isna().all().all()


def test_merge_query_reference_grid_retains_first_occurrence_order(
    references: ReferenceFiles,
) -> None:
    uniref, uhgp, nodes, names = references
    uniref.write_text(
        ">UniRef100_exact TaxID=11\nWNNW\n>UniRef100_deeper TaxID=12\nWGGGGW\n>UniRef100_il TaxID=11\nPIIW\n"
    )
    uhgp.write_text(">UHGP\nWNGGW\n")
    groups = [["WNNW", "WGGGGW"], ["CCCCCC", " pllW ", "WNNW"]]
    parts = [
        scan_peptides(group, references, reference_partition=index, reference_partitions=3)
        for group in groups
        for index in range(3)
    ]
    for order, expected_queries in (
        (parts, ["WNNW", "WGGGGW", "CCCCCC", "PIIW"]),
        (list(reversed(parts)), ["CCCCCC", "PIIW", "WNNW", "WGGGGW"]),
    ):
        merged = merge_partitions(order, nodes, names)
        assert merged["norm"].tolist() == expected_queries
        pd.testing.assert_frame_equal(merged, scan_peptides(expected_queries, references))


@pytest.mark.parametrize(
    ("partition", "partition_count"),
    [(-1, 2), (2, 2), (0, 0), (0, -1), (0.5, 2), (0, 1.5), (True, 2), (0, True)],
)
def test_invalid_reference_partition_is_rejected(
    references: ReferenceFiles, partition: float, partition_count: float
) -> None:
    with pytest.raises(ValueError, match="reference_partition"):
        scan_peptides([], references, reference_partition=partition, reference_partitions=partition_count)


def test_merging_no_queries_preserves_empty_schema(references: ReferenceFiles) -> None:
    _, _, nodes, names = references
    empty = scan_peptides([], references)
    pd.testing.assert_frame_equal(merge_partitions([], nodes, names), empty)
    pd.testing.assert_frame_equal(merge_partitions([empty, empty], nodes, names), empty)
