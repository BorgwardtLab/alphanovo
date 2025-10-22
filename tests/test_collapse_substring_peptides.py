# ruff: noqa: E402
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import alphanovo

LOCAL_ALPHANOVO_PATH = PROJECT_ROOT / "alphanovo"
if str(LOCAL_ALPHANOVO_PATH) not in alphanovo.__path__:
    alphanovo.__path__.insert(0, str(LOCAL_ALPHANOVO_PATH))

sys.modules.pop("alphanovo.utils.collapse_substring_peptides", None)

from alphanovo.utils.collapse_substring_peptides import collapse_peptides, map_substrings_to_superstrings


def test_peptidic_superstring_absorbs_substrings():
    peptides = ["PEPTIDEK", "EPTID", "TIDEK", "PEPTIDEK"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping["PEPTIDEK"] == "PEPTIDEK"
    assert mapping["EPTID"] == "PEPTIDEK"
    assert mapping["TIDEK"] == "PEPTIDEK"

    collapsed = collapse_peptides(peptides)
    assert collapsed == ["PEPTIDEK"]


def test_sequences_without_overlap_remain_unchanged():
    peptides = ["AAA", "BBB", "CCC"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping == {"AAA": "AAA", "BBB": "BBB", "CCC": "CCC"}
    assert collapse_peptides(peptides) == peptides


def test_longest_superstring_preferred_and_ties_break_lexicographically():
    peptides = ["ACDE", "XACDEY", "ZACDEX"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping["ACDE"] == "XACDEY"
    assert mapping["XACDEY"] == "XACDEY"
    assert mapping["ZACDEX"] == "ZACDEX"

    collapsed = collapse_peptides(peptides)
    assert collapsed == ["XACDEY", "ZACDEX"]


def test_transitive_collapsing_through_multiple_lengths():
    peptides = ["AC", "CACD", "ACD"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping == {"AC": "CACD", "CACD": "CACD", "ACD": "CACD"}
    assert collapse_peptides(peptides) == ["CACD"]


def test_isoleucine_leucine_agnostic_collapsing():
    peptides = ["PEPTLDEK", "PEPTIDEK", "EPTIDE"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping["PEPTLDEK"] == "PEPTLDEK"
    assert mapping["PEPTIDEK"] == "PEPTLDEK"
    assert mapping["EPTIDE"] == "PEPTLDEK"

    collapsed = collapse_peptides(peptides)
    assert collapsed == ["PEPTLDEK"]


def test_collapse_peptides_accepts_iterables():
    collapsed = collapse_peptides(pep for pep in ["PEPTIDEK", "EPTID"])
    assert collapsed == ["PEPTIDEK"]
