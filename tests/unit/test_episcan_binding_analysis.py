"""Check sequence identity and completeness of the presentation evidence export."""

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.episcan_binding_analysis import (
    annotate_correspondence,
    join_predictions,
    peptide_table,
)


@pytest.fixture
def sources():
    screen = pd.DataFrame(
        {
            "peptide": ["ILWPVEITL", "KQLDMQLFV"],
            "length": [9, 9],
            "rank": [1, 2],
            "replicate_1": [0.8, -0.4],
            "replicate_2": [0.1, -0.2],
            "weighted_log2fc": [0.45, -0.3],
            "is_binder": [True, False],
        }
    )
    predictions = pd.DataFrame(
        {
            "peptide": ["KQLDMQLFV", "ILWPVEITL"],
            "allele": ["HLA-A02:01", "HLA-A02:01"],
            "score_el": [0.001, 0.8],
            "rank_el_percent": [98.0, 0.1],
        }
    )
    identity = pd.DataFrame(
        {
            "screened_peptide": ["ILWPVEITL", "KQLDMQLFV"],
            "positive": [True, False],
            "identity": ["I/L-identical", "isobaric-only"],
            "compatible_assignments": [1, 2],
        }
    )
    crosswalk = pd.DataFrame(
        {
            "screened_peptide": ["ILWPVEITL", "KQLDMQLFV", "KQLDMQLFV"],
            "positive": [True, False, False],
            "DIA_assignment": ["IIWPVEITI", "KQIDMQIFV", "KQIDMQIFL"],
            "substitution_depth": [0, 1, 2],
            "source_category": ["intORF", "Novel", "Novel"],
            "origin": ["alphanovo", "alphanovo", "alphanovo"],
        }
    )
    detections = pd.DataFrame(
        {
            "peptide": ["ILWPVEITL", "KQLDMQLFV", "KQLDMQLFL"],
            "population": ["Noncanonical"] * 3,
            "C7": [False, True, False],
            "C8": [False] * 3,
            "C9": [False, False, True],
            "C10": [False] * 3,
            "C11": [True, False, False],
            "C12": [False] * 3,
            "D1": [False] * 3,
            "D2": [False] * 3,
        }
    )
    return screen, predictions, identity, crosswalk, detections


def test_retains_encoded_spelling_and_high_rank_negative(sources):
    screen, predictions, identity, crosswalk, detections = sources
    joined = join_predictions(screen, predictions, identity)
    pairs = annotate_correspondence(crosswalk, detections)
    result = peptide_table(joined, pairs).set_index("screened_peptide")
    assert list(result.index) == ["ILWPVEITL", "KQLDMQLFV"]
    assert result.loc["KQLDMQLFV", "rank_el_percent"] == 98.0
    assert result.loc["KQLDMQLFV", "compatible_assignments"] == 2
    assert result.loc["KQLDMQLFV", "source_cell_lines"] == "NF90-8;S462"
    assert result.loc["ILWPVEITL", "source_cell_lines"] == "ST88-14"
    assert result.loc["KQLDMQLFV", "minimum_substitution_depth"] == 1
    assert result.loc["ILWPVEITL", "positive_response"]


def test_missing_prediction_rejected(sources):
    screen, predictions, identity, _, _ = sources
    with pytest.raises(AssertionError):
        join_predictions(screen, predictions.iloc[:1], identity)


def test_normalized_prediction_spelling_rejected(sources):
    screen, predictions, identity, _, _ = sources
    predictions = predictions.copy()
    predictions["peptide"] = predictions["peptide"].str.replace("L", "I", regex=False)
    with pytest.raises(AssertionError):
        join_predictions(screen, predictions, identity)


def test_unobserved_dia_assignment_rejected(sources):
    _, _, _, crosswalk, detections = sources
    crosswalk = crosswalk.copy()
    crosswalk.loc[0, "DIA_assignment"] = "UNKNOWN"
    with pytest.raises(AssertionError):
        annotate_correspondence(crosswalk, detections)
