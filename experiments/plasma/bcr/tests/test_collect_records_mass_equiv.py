"""Mass-equivalent record collection in :mod:`05_match_peptides_to_bcr`.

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


def make_pool(il_seq: str, *, sequence_id: str = "REC1") -> pc.Pool:
    """A single-record pool wrapping ``il_seq`` verbatim, with minimal metadata."""
    meta = pd.DataFrame(
        [{"sequence_id": sequence_id, "locus": "IGH", "v_call": "IGHV1-1", "j_call": "IGHJ1", "cdr3_aa": "CARXXX"}]
    )
    return pc.Pool(ind=1, il_seq=il_seq, starts=np.array([0]), lens=np.array([len(il_seq)]), _meta_df=meta)


def test_exact_mode_cannot_locate_a_record_reachable_only_through_a_variant() -> None:
    """Regression: default (``mass_equiv=False``) behaviour is the pre-existing exact scan."""
    pool = make_pool("XXPEPTGGXX")

    rows = collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=False)

    assert rows == []


def test_exact_mode_still_locates_the_literal_spelling() -> None:
    pool = make_pool("XXPEPTNXX")

    rows = collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=False)

    assert len(rows) == 1
    assert rows[0]["peptide_il"] == "PEPTN"
    assert rows[0]["matched_spelling"] == "PEPTN"
    assert rows[0]["sequence_id"] == "REC1"


def test_mass_equiv_locates_a_record_only_reachable_through_a_variant() -> None:
    """The peptide is individual-specific through the ``N``<->``GG`` mass-equivalent swap."""
    pool = make_pool("XXPEPTGGXX")

    rows = collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=True)

    assert len(rows) == 1
    assert rows[0]["peptide_il"] == "PEPTN"
    assert rows[0]["peptide"] == "PEPTN"
    assert rows[0]["matched_spelling"] == "PEPTGG"
    assert rows[0]["sequence_id"] == "REC1"


def test_mass_equiv_still_reports_the_literal_spelling_when_present() -> None:
    pool = make_pool("XXPEPTNXX")

    rows = collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=True)

    assert len(rows) == 1
    assert rows[0]["matched_spelling"] == "PEPTN"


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

    rows = collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=True)

    matched = {(r["sequence_id"], r["matched_spelling"]) for r in rows}
    assert matched == {("REC1", "PEPTN"), ("REC2", "PEPTGG")}


def test_empty_specific_set_short_circuits_without_building_an_automaton() -> None:
    pool = make_pool("XXPEPTNXX")

    assert collect_records(pool, set(), {}, ind=1, mass_equiv=True) == []


@pytest.mark.parametrize("mass_equiv", [False, True])
def test_a_peptide_absent_from_the_pool_yields_no_record(mass_equiv: bool) -> None:
    pool = make_pool("UNRELATEDSEQUENCE")

    assert collect_records(pool, {"PEPTN"}, {"PEPTN": {"PEPTN"}}, ind=1, mass_equiv=mass_equiv) == []
