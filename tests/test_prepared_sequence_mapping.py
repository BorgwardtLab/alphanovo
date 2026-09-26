"""Behavioral comparisons for reusable peptide query indices."""

from itertools import product

import pytest

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.prepared_sequence_mapping import PreparedSequenceIndex


def _public_hits(queries, fasta, normalizer):
    _, peptide_to_proteins, _ = peptide_search((sequence for _, sequence in queries), fasta, normalizer=normalizer)
    return {
        (query_id, record_id) for query_id, sequence in queries for record_id in peptide_to_proteins.get(sequence, ())
    }


def test_alias_owners_survive_overlaps_and_repeated_occurrences():
    queries = [
        (9223372036854775807, " il "),
        (-9223372036854775808, "LL"),
        (41, "II"),
        (7, "II"),
        (101, "I"),
        (12, "III"),
        (56, "AII"),
        (99, "XYZ"),
        (18, ""),
    ]
    fasta = {"record:1": " aiillii ", "record:2": "II", "empty": "", "absent": "XYZ"}
    index = PreparedSequenceIndex.build(iter(queries))
    hits = list(index.iter_hits(fasta))

    assert set(hits) == _public_hits(queries, fasta, normalize_peptide_sequence)
    assert len(hits) == len(set(hits))
    assert {(query_id, "record:2") for query_id in (9223372036854775807, -9223372036854775808, 41, 7, 101)} <= set(hits)
    assert index.query_count == len(queries)


@pytest.mark.parametrize("normalizer", [str, normalize_peptide_sequence])
def test_all_short_queries_match_public_suffix_and_overlap_results(normalizer):
    queries = [
        (query_id, "".join(residues))
        for query_id, residues in enumerate(
            (residues for length in range(1, 4) for residues in product("AIL", repeat=length)), start=1
        )
    ]
    fasta = {f"record:{record_id}": "".join(residues) for record_id, residues in enumerate(product("AIL", repeat=4))}
    fasta["lowercase"] = " ailail "
    fasta["no-match"] = "XYZ"
    index = PreparedSequenceIndex.build(iter(queries), normalizer=normalizer)
    hits = list(index.iter_hits(fasta, normalizer=normalizer))

    assert set(hits) == _public_hits(queries, fasta, normalizer)
    assert len(hits) == len(set(hits))


def test_index_reuse_preserves_distinct_record_keys_and_chunk_boundaries():
    queries = [(3, "PEPTIDE"), (9, "PTL"), (5, "PEPTIDE"), (17, "XYZ")]
    chunks = [
        {"same-source-header:record:1": "PEPTIDEPEPTIDE", "left-boundary": "PEP"},
        {},
        {"same-source-header:record:2": "peptlde", "right-boundary": "TIDE"},
        {"no-match": "AA"},
    ]
    index = PreparedSequenceIndex.build(iter(queries))
    hits = [hit for chunk in chunks for hit in index.iter_hits(chunk)]
    full_reference = {record_id: sequence for chunk in chunks for record_id, sequence in chunk.items()}
    expected = _public_hits(queries, full_reference, normalize_peptide_sequence)

    assert set(hits) == expected
    assert len(hits) == len(expected)
    assert (3, "same-source-header:record:1") in expected
    assert (3, "same-source-header:record:2") in expected
    assert set(index.iter_hits(full_reference)) == expected
    assert set(index.iter_hits(chunks[0])) == _public_hits(queries, chunks[0], normalize_peptide_sequence)


@pytest.mark.parametrize("queries", [[], [(11, ""), (29, " \t ")]])
def test_no_searchable_queries_are_counted_but_never_match(queries):
    index = PreparedSequenceIndex.build(iter(queries))

    assert index.query_count == len(queries)
    assert list(index.iter_hits({"empty": "", "protein": "PEPTIDE"})) == []
    assert list(index.iter_hits({})) == []
