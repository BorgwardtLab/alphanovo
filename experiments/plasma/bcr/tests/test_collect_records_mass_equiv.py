"""Record collection under the full matching relation in :mod:`05_match_peptides_to_bcr`.

Module name starts with a digit, so it is loaded via ``importlib`` rather than a
normal ``import`` statement (``conftest.py`` puts the ``bcr`` directory on
``sys.path``).
"""

import importlib

import numpy as np
import pandas as pd
import pipeline_core as pc
import pytest

stage05 = importlib.import_module("05_match_peptides_to_bcr")
collect_records = stage05.collect_records

CAM_SPELLING = "MY[Carbamidomethyl@C]ADEFHK"


def make_pool(il_seq: str, *, sequence_id: str = "REC1") -> pc.Pool:
    """A single-record pool wrapping ``il_seq`` verbatim, with minimal metadata."""
    meta = pd.DataFrame(
        [{"sequence_id": sequence_id, "locus": "IGH", "v_call": "IGHV1-1", "j_call": "IGHJ1", "cdr3_aa": "CARXXX"}]
    )
    return pc.Pool(ind=1, il_seq=il_seq, starts=np.array([0]), lens=np.array([len(il_seq)]), _meta_df=meta)


def index_for(peptides: set[str], *, mass_equiv: bool, modified: dict[str, set[str]] | None = None) -> dict:
    """The search index arguments a caller passes in, built the way stage 05 builds them once."""
    automaton, variant_index = pc.build_search_index(peptides, mass_equiv=mass_equiv, modified=modified)
    return {"automaton": automaton, "variant_index": variant_index}


def test_exact_mode_cannot_locate_a_record_reachable_only_through_a_variant() -> None:
    """Regression: the exact relation is the pre-existing exact scan."""
    pool = make_pool("XXPEPTGGXX")

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=False)
    )

    assert rows == []


def test_exact_mode_still_locates_the_literal_spelling() -> None:
    pool = make_pool("XXPEPTNXX")

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=False)
    )

    assert len(rows) == 1
    assert rows[0]["peptide_il"] == "PEPTN"
    assert rows[0]["matched_spelling"] == "PEPTN"
    assert rows[0]["match_layer"] == "exact"
    assert rows[0]["sequence_id"] == "REC1"


def test_mass_equiv_locates_a_record_only_reachable_through_a_variant() -> None:
    """The peptide is individual-specific through the ``N``<->``GG`` mass-equivalent swap."""
    pool = make_pool("XXPEPTGGXX")

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=True)
    )

    assert len(rows) == 1
    assert rows[0]["peptide"] == "PEPTN"
    assert rows[0]["matched_spelling"] == "PEPTGG"
    assert rows[0]["match_layer"] == "mass_equivalent"
    assert rows[0]["sequence_id"] == "REC1"


def test_mass_equiv_still_reports_the_literal_spelling_when_present() -> None:
    pool = make_pool("XXPEPTNXX")

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=True)
    )

    assert len(rows) == 1
    assert rows[0]["matched_spelling"] == "PEPTN"
    assert rows[0]["match_layer"] == "exact"


def test_a_carbamidomethyl_spelling_locates_a_record_the_swap_layer_misses() -> None:
    """``C`` spelled ``CG`` is the layer the FASTA extension applied and the swap table does not."""
    pool = make_pool("XXMYCGADEFHKXX")
    peptides = {"MYCADEFHK"}

    without = collect_records(
        pool, peptides, {"MYCADEFHK": {"MYCADEFHK"}}, 1, patterns={}, **index_for(peptides, mass_equiv=True)
    )
    with_cam = collect_records(
        pool,
        peptides,
        {"MYCADEFHK": {"MYCADEFHK"}},
        1,
        patterns={},
        **index_for(peptides, mass_equiv=True, modified={"MYCADEFHK": {CAM_SPELLING}}),
    )

    assert without == []
    assert [(row["matched_spelling"], row["match_layer"]) for row in with_cam] == [("MYCGADEFHK", "mass_equivalent")]


def test_the_anchor_bag_layer_names_the_record_that_fills_the_unresolved_region() -> None:
    """The bag's residues are reordered in the record, which no single mass-equivalent swap reaches."""
    pool = make_pool("XXMASTEREDKFXX")
    peptides = {"MASTERKDEF"}
    patterns, unsearchable = pc.bag_patterns({"MASTERKDEF": {"MASTER[KDE]F"}})

    assert unsearchable == set()
    rows = collect_records(
        pool, peptides, {"MASTERKDEF": {"MASTERKDEF"}}, 1, patterns=patterns, **index_for(peptides, mass_equiv=True)
    )

    assert len(rows) == 1
    assert rows[0]["sequence_id"] == "REC1"
    assert rows[0]["matched_spelling"] == "MASTER[KDE]F"
    assert rows[0]["match_layer"] == "anchor_bag"


def test_the_anchor_bag_layer_is_restricted_to_the_individual_specific_peptides() -> None:
    """A pattern whose peptide did not survive specificity is never searched for."""
    pool = make_pool("XXMASTEREDKFXX")
    patterns, _ = pc.bag_patterns({"MASTERKDEF": {"MASTER[KDE]F"}})

    rows = collect_records(
        pool,
        {"PEPTN"},
        {"PEPTN": {"PEPTN"}, "MASTERKDEF": {"MASTERKDEF"}},
        1,
        patterns=patterns,
        **index_for({"PEPTN", "MASTERKDEF"}, mass_equiv=True),
    )

    assert rows == []


def test_mass_equiv_records_every_matched_record_for_a_variant_only_hit() -> None:
    """Two records containing the peptide: one via its own spelling, one via a variant."""
    meta = pd.DataFrame(
        [
            {"sequence_id": "REC1", "locus": "IGH", "v_call": "IGHV1-1", "j_call": "IGHJ1", "cdr3_aa": "CARXXX"},
            {"sequence_id": "REC2", "locus": "IGK", "v_call": "IGKV1-1", "j_call": "IGKJ1", "cdr3_aa": "CQQXXX"},
        ]
    )
    seq = "AAPEPTNAA*BBPEPTGGBB"
    pool = pc.Pool(
        ind=1,
        il_seq=seq,
        starts=np.array([0, seq.index("BBPEPTGGBB")]),
        lens=np.array([len("AAPEPTNAA"), len("BBPEPTGGBB")]),
        _meta_df=meta,
    )

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=True)
    )

    matched = {(r["sequence_id"], r["matched_spelling"]) for r in rows}
    assert matched == {("REC1", "PEPTN"), ("REC2", "PEPTGG")}


def test_empty_specific_set_short_circuits_without_touching_the_pool() -> None:
    pool = make_pool("XXPEPTNXX")

    assert collect_records(pool, set(), {}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=True)) == []


@pytest.mark.parametrize("mass_equiv", [False, True])
def test_a_peptide_absent_from_the_pool_yields_no_record(mass_equiv: bool) -> None:
    pool = make_pool("UNRELATEDSEQUENCE")

    rows = collect_records(
        pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=mass_equiv)
    )

    assert rows == []


def test_a_specific_peptide_with_no_original_spelling_fails_loudly() -> None:
    pool = make_pool("XXPEPTNXX")

    with pytest.raises(AssertionError):
        collect_records(pool, {"PEPTN"}, {}, 1, patterns={}, **index_for({"PEPTN"}, mass_equiv=True))
