"""Assay sequence identity, native match depth and positivity preservation."""

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.presentation_identity_audit import identity_tables, matching_assignments


def test_native_depth_preserves_all_assignments_and_il_identity():
    swaps = {"Q": ("AG",), "N": ("GG",)}
    assert matching_assignments("LQN", {"IQN", "IAGGG", "IAGQ"}, swaps) == {"IQN": 0, "IAGGG": 2}


def test_exact_and_isobaric_subsets_do_not_change_assay_positivity():
    screen = pd.DataFrame(
        [
            {"peptide": "LQN", "rank": 1, "is_binder": True, "in_noncanonical": True},
            {"peptide": "PEPTQDE", "rank": 2, "is_binder": False, "in_noncanonical": True},
        ]
    )
    detections = pd.DataFrame(
        [
            {"peptide": "IQN", "population": "Noncanonical", "origin": "folded", "category": "Other reference"},
            {"peptide": "PEPTAGDE", "population": "Noncanonical", "origin": "alphanovo", "category": "Novel"},
            {"peptide": "PEPTQDE", "population": "Canonical", "origin": "canonical", "category": "Canonical"},
        ]
    )
    summary, crosswalk = identity_tables(screen, detections, {"Q": ("AG",)})
    assert summary.identity.to_list() == ["I/L-identical", "isobaric-only"]
    assert summary.positive.to_list() == [True, False]
    assert crosswalk.substitution_depth.to_list() == [0, 1]
    assert crosswalk.origin.to_list() == ["folded", "alphanovo"]


def test_unreproducible_match_is_rejected():
    screen = pd.DataFrame([{"peptide": "PEPTIDE", "rank": 1, "is_binder": True, "in_noncanonical": True}])
    detections = pd.DataFrame(
        [
            {"peptide": "AAAKR", "population": "Noncanonical", "origin": "alphanovo", "category": "Novel"},
        ]
    )
    with pytest.raises(ValueError, match="cannot reproduce"):
        identity_tables(screen, detections, {})
