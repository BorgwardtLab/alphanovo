"""Differential contracts for reusable anchor-bag query indices."""

from random import Random
from types import MappingProxyType

import pytest

from alphanovo.utils.anchor_bag_matcher import VERIFY_CHUNK_SIZE, anchor_bag_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.prepared_bag_mapping import PreparedBagIndex


def _expected_hits(queries, fasta, normalizer=normalize_peptide_sequence):
    _, patterns_to_proteins, _ = anchor_bag_search(
        [pattern for _, pattern in queries],
        fasta,
        normalizer=normalizer,
        expand_mass_equivalents=False,
        find_any=False,
    )
    return {
        (query_id, record_id) for query_id, pattern in queries for record_id in patterns_to_proteins.get(pattern, ())
    }


@pytest.mark.parametrize("normalizer", [str, normalize_peptide_sequence])
def test_compositions_eligibility_normalization_and_aliases(normalizer):
    queries = [
        (1, "PEPTIDE"),
        (2**40, "PEPTLDE"),
        (-7, "PEPTIDE"),
        (4, "[AB]PEPTIDE[XY]"),
        (5, "[AB][CD]PEPTIDE"),
        (6, "PEPTIDE[]"),
        (7, "[]PEPTIDE"),
        (8, "A[BC]DEF"),
        (9, "ABC[DE]F"),
        (10, "AB[C]DE[F]GHI"),
        (11, "A[BC]D[EF]GH"),
        (12, "ABC"),
        (13, "[ABCD]"),
        (14, ""),
        (15, "[FL]ELIQQ[AM]"),
        (16, "[FI]EIIQQ[MA]"),
        (17, "PEPT[GG]"),
        (18, "PEPTN"),
        (19, "PEPTQ"),
        (20, "PEPT[AAB]"),
        (21, " pepTlde "),
    ]
    fasta = MappingProxyType(
        {
            "repeated": "BAPEPTIDEYXZZBAPEPTIDEYX",
            "duplicate_record": "BAPEPTIDEYXZZBAPEPTIDEYX",
            "adjacent_bags": "BADCPEPTIDE",
            "spaced": "ACBDEFZZABCEDFZZABCDEFGHI",
            "spaced_mismatch": "AXXDEFZZABXXDEF",
            "ineligible": "ACBDFEGH",
            "normalized_bags": "FIEIIQQMA",
            "mass_single": "PEPTN",
            "mass_bag": "PEPTGG",
            "mass_q": "PEPTQ",
            "mass_ag": "PEPTAG",
            "bag_counts": "PEPTBAA",
            "wrong_counts": "PEPTABB",
            "empty": "",
        },
    )
    index = PreparedBagIndex.build(iter(queries), normalizer=normalizer)
    hits = list(index.iter_hits(fasta, normalizer=normalizer))

    assert index.query_count == len(queries)
    assert set(hits) == _expected_hits(queries, fasta, normalizer)
    assert len(hits) == len(set(hits))
    assert {(1, "repeated"), (-7, "repeated"), (1, "duplicate_record")} <= set(hits)
    assert not {query_id for query_id, _ in hits} & {11, 12, 13, 14}
    assert (17, "mass_single") not in hits
    assert (18, "mass_bag") not in hits
    assert (19, "mass_ag") not in hits
    assert (20, "bag_counts") in hits
    assert (20, "wrong_counts") not in hits


def test_seed_offsets_and_terminal_bags_do_not_cross_record_boundaries():
    queries = [
        (1, "[AB]PEPTIDE"),
        (2, "PEPTIDE[XY]"),
        (3, "[AB][CD]PEPTIDE"),
        (4, "PEPTIDE"),
        (5, "PEPTIDE[]"),
        (6, "A[BC]DEF"),
    ]
    fasta = {
        "seed_at_start": "PEPTIDE",
        "left_fragment": "BA",
        "seed_without_bag": "PEPTIDE",
        "right_fragment": "YX",
        "anchor_prefix": "PEP",
        "anchor_suffix": "TIDE",
        "spaced_prefix": "ACB",
        "spaced_suffix": "DEF",
        "terminal_left": "BAPEPTIDE",
        "terminal_right": "PEPTIDEYX",
        "terminal_adjacent": "BADCPEPTIDE",
        "empty": "",
        "short_final_record": "PEPTIDEY",
    }
    hits = list(PreparedBagIndex.build(queries).iter_hits(fasta))

    assert set(hits) == _expected_hits(queries, fasta)
    assert len(hits) == len(set(hits))
    assert {record_id for query_id, record_id in hits if query_id == 1} == {"terminal_left"}
    assert {record_id for query_id, record_id in hits if query_id == 2} == {"terminal_right"}
    assert {record_id for query_id, record_id in hits if query_id == 3} == {"terminal_adjacent"}
    assert not any(query_id == 6 for query_id, _ in hits)


def test_occurrences_across_verification_chunks_emit_each_record_once():
    queries = [(1, "AAAA"), (2, "[A]AAAA[A]"), (3, "AAA[A]A"), (4, "AAAA")]
    fasta = {
        "many_occurrences": "A" * (VERIFY_CHUNK_SIZE + 12),
        "next_record": "AAAAAA",
        "too_short": "AA",
    }
    index = PreparedBagIndex.build(queries)
    hits = list(index.iter_hits(fasta))

    expected = {(query_id, record_id) for query_id, _ in queries for record_id in ("many_occurrences", "next_record")}
    assert set(hits) == expected == _expected_hits(queries, fasta)
    assert len(hits) == len(expected)


def test_reusable_reference_chunks_and_interleaved_scans():
    queries = [(1, "[AB]PEPTLDE[XY]"), (2, "A[BC]DEF"), (3, "PEPTIDE"), (4, "ABC"), (5, "NOTFOUND")]
    chunks = [
        {"first": "BAPEPTIDEYX", "empty": ""},
        {"second": "ACBDEFZZACBDEF", "same_sequence_new_record": "BAPEPTIDEYX"},
        {"irrelevant": "XXXX"},
        {},
    ]
    index = PreparedBagIndex.build(queries)
    first_scan = index.iter_hits(chunks[0])
    first_hit = next(first_scan)
    second_hits = list(index.iter_hits(chunks[1]))
    first_hits = [first_hit, *first_scan]
    remaining_hits = [hit for chunk in chunks[2:] for hit in index.iter_hits(chunk)]
    combined_fasta = {record_id: sequence for chunk in chunks for record_id, sequence in chunk.items()}

    assert set(first_hits) == _expected_hits(queries, chunks[0])
    assert set(second_hits) == _expected_hits(queries, chunks[1])
    assert set(first_hits + second_hits + remaining_hits) == _expected_hits(queries, combined_fasta)
    assert list(index.iter_hits(chunks[0])) == first_hits
    assert index.query_count == len(queries)


def test_generated_bag_permutations_and_secondary_anchors_match_public_search():
    rng = Random(716)  # noqa: S311 -- deterministic scientific differential cases, not security
    queries = []
    fasta = {}
    for query_id in range(40):
        prefix = "".join(rng.choices("ACDEFGHIKMNPQRSTVWY", k=rng.randrange(1, 4)))
        bag = "".join(rng.choices("ACDEFGHIKMNPQRSTVWY", k=rng.randrange(0, 6)))
        suffix = "".join(rng.choices("ACDEFGHIKMNPQRSTVWY", k=rng.randrange(3, 8)))
        queries.append((query_id, f"{prefix}[{bag}]{suffix}"))
        permutation = "".join(rng.sample(bag, k=len(bag)))
        sequence = prefix + permutation + suffix
        fasta[f"positive_{query_id}"] = sequence + "ZZ" + sequence
        fasta[f"wrong_composition_{query_id}"] = prefix + "Z" * len(bag) + suffix
        fasta[f"wrong_secondary_{query_id}"] = "Z" * len(prefix) + permutation + suffix
    index = PreparedBagIndex.build(queries)
    hits = list(index.iter_hits(fasta))

    assert set(hits) == _expected_hits(queries, fasta)
    assert {(query_id, f"positive_{query_id}") for query_id, _ in queries} <= set(hits)
    assert len(hits) == len(set(hits))


@pytest.mark.parametrize("queries", [[], [(1, ""), (2, "ABC"), (3, "[ACDE]"), (4, "AB[C]DE")]])
def test_empty_or_unsearchable_index_keeps_query_count(queries):
    index = PreparedBagIndex.build(iter(queries))

    assert index.query_count == len(queries)
    assert list(index.iter_hits({"reference": "ABCDEPEPTIDE"})) == []
    assert list(index.iter_hits({})) == []
