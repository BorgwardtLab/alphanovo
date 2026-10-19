"""Disjoint populations in the Figure 6 analysis."""

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import mpnst_dia
from experiments.dark_immunopeptidome.tables import (
    annotate_phase1,
    annotate_variants,
    category_counts,
    mark_phase1_orfs,
    population_tables,
    response_screen,
    screen_overlap,
)


@pytest.fixture
def matrix():
    """Provide canonical and noncanonical peptides with distinct C-terminal responses."""
    frame = pd.DataFrame(
        {
            "peptide": ["CANA", "CANI", "DARKA", "DARKI"],
            "population": [mpnst_dia.CANONICAL, mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL, mpnst_dia.NONCANONICAL],
            "origin": ["canonical", "canonical", "alphanovo", "folded"],
            "category": ["", "", mpnst_dia.NOVEL, "5' uORF"],
        }
    )
    for line, (untreated, treated) in mpnst_dia.CELL_LINE_WELLS.items():
        frame[untreated] = [True, True, True, True] if line == "ST88-14" else False
        frame[treated] = True if line == "ST88-14" else [True, False, False, True]
    return frame


def test_counts_split_populations_per_well(matrix):
    counts, _ = population_tables(matrix)
    treated = counts[counts.condition.eq("+")].set_index("line")
    assert treated.loc["ST88-14", "Canonical"] == 2
    assert treated.loc["ST88-14", "Noncanonical"] == 2
    assert treated.loc["ST88-3", "Canonical"] == 1
    assert treated.loc["ST88-3", "Noncanonical"] == 1
    untreated = counts[counts.condition.eq("-")].set_index("line")
    assert untreated.loc["S462", "Canonical"] == 0


def test_residue_fractions_are_per_population(matrix):
    _, response = population_tables(matrix)
    response = response.set_index("residue")
    assert response.loc["A", "Canonical"] == pytest.approx(np.log2(0.8 / 0.5))
    assert response.loc["A", "Noncanonical"] == pytest.approx(np.log2(0.2 / 0.5))
    assert response.loc["I", "Canonical"] == pytest.approx(np.log2(0.2 / 0.5))
    assert response.loc["I", "Noncanonical"] == pytest.approx(np.log2(0.8 / 0.5))
    assert response.loc["A", "detections"] == 2
    assert response.loc["I", "detections"] == 5


def test_category_counts_follow_panel_order(matrix):
    classes = category_counts(matrix)
    assert classes.category.tolist() == ["5' uORF", mpnst_dia.NOVEL]
    assert classes["count"].tolist() == [1, 1]


def test_screen_overlap_reaches_il_and_two_substitutions(matrix):
    matrix = pd.concat([matrix, matrix.iloc[[2]].assign(peptide="AGGGG")], ignore_index=True)
    screen = pd.DataFrame({"peptide": ["DARKL", "CANA", "ANN", "OTHER"], "is_binder": [True, False, True, False]})
    overlap = screen_overlap(screen, matrix)
    assert overlap.in_noncanonical.tolist() == [True, False, True, False]
    assert overlap.in_canonical.tolist() == [False, True, False, False]


def test_mark_phase1_orfs_names_only_binding_peptideins():
    screen = pd.DataFrame({"peptide": ["SLHHGPVAPL", "AEIMGKLLA", "OTHER"], "is_binder": [True, False, False]})
    hits = pd.DataFrame(
        {
            "peptide": ["SIHHGPVAPI", "AEIMGKIIA"],
            "gene": ["PSMB8-AS1", "SEC31A"],
            "annotation_decision": ["peptidein", "peptidein"],
        }
    )
    marked = mark_phase1_orfs(screen, hits)
    assert marked["phase1_orf"].tolist() == [True, True, False]
    assert marked["peptidein"].tolist() == ["PSMB8-AS1", "", ""]


def test_annotate_phase1_moves_only_novel_peptides(matrix):
    novel = matrix.loc[
        matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL), "peptide"
    ]
    annotated = matrix.loc[matrix["category"].eq("5' uORF"), "peptide"]
    hits = pd.DataFrame({"peptide": [novel.iloc[0], annotated.iloc[0]], "biotype": ["uoORF", "dORF"]})
    result = annotate_phase1(matrix, hits)
    assert result.loc[result["peptide"].eq(novel.iloc[0]), "category"].item() == "5' Overlap uORF"
    assert result.loc[result["peptide"].eq(annotated.iloc[0]), "category"].item() == "5' uORF"
    assert result["category"].eq(mpnst_dia.NOVEL).sum() == matrix["category"].eq(mpnst_dia.NOVEL).sum() - 1


def test_annotate_variants_moves_explained_novel_peptides(matrix):
    novel = matrix.loc[matrix["category"].eq(mpnst_dia.NOVEL), "peptide"].iloc[0]
    annotated = matrix.loc[matrix["category"].eq("5' uORF"), "peptide"].iloc[0]
    detected = pd.DataFrame({"peptide": [novel, annotated], "line": ["ST88-14", "ST88-14"]})
    result = annotate_variants(matrix, detected)
    assert result.loc[result["peptide"].eq(novel), "category"].item() == mpnst_dia.VARIANT
    assert result.loc[result["peptide"].eq(annotated), "category"].item() == "5' uORF"


@pytest.fixture
def binding_screen():
    screen = pd.DataFrame(
        {
            "peptide": ["AILPEPTIDE", "ALLPEPTIDE", "VVVVVVVVV"],
            "rank": [2, 1, 3],
            "weighted_log2fc": [0.4, 2.0, -0.2],
            "is_binder": [True, True, False],
        }
    )
    predictions = pd.DataFrame(
        {"peptide": ["VVVVVVVVV", "ALLPEPTIDE", "AILPEPTIDE"], "rank_el_percent": [0.1, 0.5, 0.2]}
    ).assign(allele="HLA-A02:01")
    return screen, predictions


def test_response_screen_preserves_exact_spelling_response_and_rank(binding_screen):
    screen, predictions = binding_screen
    selected = response_screen(screen, predictions)
    pd.testing.assert_frame_equal(
        selected[screen.columns].reset_index(drop=True),
        screen.iloc[[0, 2]].assign(rank=[1, 2]).reset_index(drop=True),
    )
    assert selected.rank_el_percent.tolist() == [0.2, 0.1]


@pytest.mark.parametrize(
    ("column", "value"),
    [("peptide", "MISSING"), ("allele", "HLA-A02:05"), ("rank_el_percent", np.nan), ("rank_el_percent", 101)],
)
def test_response_screen_rejects_mismatched_or_invalid_predictions(binding_screen, column, value):
    screen, predictions = binding_screen
    predictions.loc[0, column] = value
    with pytest.raises(ValueError):
        response_screen(screen, predictions)


def test_response_screen_rejects_duplicate_predictions(binding_screen):
    screen, predictions = binding_screen
    with pytest.raises(ValueError):
        response_screen(screen, pd.concat([predictions, predictions.iloc[[0]]]))
