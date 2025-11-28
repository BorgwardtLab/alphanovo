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


def test_peptidic_superstring_absorbs_substrings(test_peptide_with_k):
    peptides = [test_peptide_with_k, "EPTID", "TIDEK", test_peptide_with_k]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping[test_peptide_with_k] == test_peptide_with_k
    assert mapping["EPTID"] == test_peptide_with_k
    assert mapping["TIDEK"] == test_peptide_with_k

    collapsed = collapse_peptides(peptides)
    assert collapsed == [test_peptide_with_k]


def test_sequences_without_overlap_remain_unchanged():
    peptides = ["AAA", "BBB", "CCC"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping == {"AAA": "AAA", "BBB": "BBB", "CCC": "CCC"}
    assert collapse_peptides(peptides) == peptides


def test_longest_superstring_preferred_and_ties_break_lexicographically(test_peptide_acde):
    peptides = [test_peptide_acde, "XACDEY", "ZACDEX"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping[test_peptide_acde] == "XACDEY"
    assert mapping["XACDEY"] == "XACDEY"
    assert mapping["ZACDEX"] == "ZACDEX"

    collapsed = collapse_peptides(peptides)
    assert collapsed == ["XACDEY", "ZACDEX"]


def test_transitive_collapsing_through_multiple_lengths(test_peptide_acd):
    peptides = ["AC", "CACD", test_peptide_acd]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping == {"AC": "CACD", "CACD": "CACD", test_peptide_acd: "CACD"}
    assert collapse_peptides(peptides) == ["CACD"]


def test_isoleucine_leucine_agnostic_collapsing(test_peptide_with_k):
    peptides = ["PEPTLDEK", test_peptide_with_k, "EPTIDE"]

    mapping = map_substrings_to_superstrings(peptides)
    assert mapping["PEPTLDEK"] == "PEPTLDEK"
    assert mapping[test_peptide_with_k] == "PEPTLDEK"
    assert mapping["EPTIDE"] == "PEPTLDEK"

    collapsed = collapse_peptides(peptides)
    assert collapsed == ["PEPTLDEK"]


def test_collapse_peptides_accepts_iterables(test_peptide_with_k):
    collapsed = collapse_peptides(pep for pep in [test_peptide_with_k, "EPTID"])
    assert collapsed == [test_peptide_with_k]
