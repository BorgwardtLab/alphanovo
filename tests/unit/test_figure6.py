"""Disjoint populations in the Figure 6 analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import mpnst_dia
from experiments.dark_immunopeptidome.figure6 import (
    EXAMPLE_PEPTIDE,
    _draw_screen,
    _flow,
)
from experiments.dark_immunopeptidome.tables import (
    annotate_phase1,
    annotate_variants,
    category_counts,
    mark_phase1_orfs,
    population_tables,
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


def test_screen_overlap_reaches_mass_equivalent_spellings(matrix):
    screen = pd.DataFrame({"peptide": ["DARKL", "CANA", "OTHER"], "is_binder": [True, False, False]})
    overlap = screen_overlap(screen, matrix)
    assert overlap.in_noncanonical.tolist() == [True, False, False]
    assert overlap.in_canonical.tolist() == [False, True, False]


@pytest.fixture
def cytometry():
    frames, records = [], []
    for panel, decades in [("f", 4), ("i", 6)]:
        for condition in ("control", "library" if panel == "f" else "ILWPVEITL"):
            for replicate in range(1, 3 if panel == "f" else 4):
                sid = f"{panel}-{condition}-{replicate}"
                frames.append(
                    pd.DataFrame({"sample_id": sid, "left": [0, 0.5], "right": [0.5, 1], "smoothed_height": [0.5, 1]})
                )
                records.append(
                    {
                        "sample_id": sid,
                        "panel": panel,
                        "condition": condition,
                        "replicate": replicate,
                        "gated_cells": 330 if replicate == 3 else 1000,
                        "transforms": {"FL10-A" if panel == "f" else "FL9-A": {"offset": 10, "decades": decades}},
                    }
                )
    return {"histograms": pd.concat(frames), "records": records}


@pytest.fixture
def figure():
    fig = plt.figure()
    yield fig
    plt.close(fig)


def test_cytometry_overlay_includes_every_replicate_with_distinct_condition_key(figure, cytometry):
    ax = figure.add_subplot()
    _flow(ax, "i", cytometry)
    assert len(ax.lines) == 6
    assert all(line.get_linestyle() == "-" for line in ax.lines)
    assert len({line.get_alpha() for line in ax.lines}) == 3
    assert len(ax.collections) == 6
    assert all(0 < fill.get_alpha() < 1 for fill in ax.collections)
    assert len({line.get_color() for line in ax.lines}) == 2
    labels = list(dict.fromkeys(line.get_label() for line in ax.lines))
    assert labels == ["control", "ILWPVEITL"]
    key = ax.get_legend()
    assert [text.get_text() for text in key.get_texts()] == labels
    assert all(handle.get_alpha() == 1 for handle in key.legend_handles)
    assert all("n=" not in text and "r3" not in text for text in labels)
    assert all("%" not in text for text in labels)
    assert all(max(line.get_ydata()) == 1 for line in ax.lines)


def test_screen_highlights_same_peptide_and_retains_all_observations(figure, cytometry):
    screen = pd.DataFrame(
        {
            "peptide": ["SLHHGPVAPL", EXAMPLE_PEPTIDE, "LAST"],
            "rank": [1, 2, 3],
            "weighted_log2fc": [4.0, 0.456, -1.8],
            "replicate_1": [3.9, 0.827, -2.0],
            "replicate_2": [4.1, 0.085, -1.6],
            "is_binder": [True, True, False],
            "phase1_orf": [True, False, True],
            "peptidein": ["PSMB8-AS1", "", ""],
        }
    )
    _draw_screen(figure, screen, cytometry)
    ranked, replicate = figure.axes[1:3]
    np.testing.assert_allclose(ranked.collections[-1].get_offsets(), [[1, 4.0], [2, 0.456]])
    np.testing.assert_allclose(replicate.collections[-1].get_offsets(), [[3.9, 4.1], [0.827, 0.085]])
    assert [t.get_text() for t in replicate.texts] == ["SLHHGPVAPL", EXAMPLE_PEPTIDE]
    labels = [t.get_text() for t in ranked.texts if t.get_text() != "2/3 binders"]
    assert labels == ["SLHHGPVAPL  PSMB8-AS1", f"{EXAMPLE_PEPTIDE}  ABL1 intORF"]
    for ax, x, y in (
        (ranked, screen["rank"], screen.weighted_log2fc),
        (replicate, screen.replicate_1, screen.replicate_2),
    ):
        assert sum(len(collection.get_offsets()) for collection in ax.collections[:2]) == len(screen)
        assert ax.get_xlim()[0] < x.min()
        assert ax.get_xlim()[1] > x.max()
        assert ax.get_ylim()[0] < y.min()
        assert ax.get_ylim()[1] > y.max()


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
