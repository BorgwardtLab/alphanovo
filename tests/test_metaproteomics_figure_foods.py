from collections import Counter
from itertools import combinations

import matplotlib as mpl
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiments.metaproteomics_explorations import figure_foods as foods
from experiments.metaproteomics_explorations import species_contribution as contribution


@pytest.fixture
def food_evidence() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "norm": ["SHARED", "ADDITION", "CANONICAL", "POTATO", "HOMONYM", "COMMON", "PLANT", "YEAST"],
            "species_taxid": [4081, 4081, 4081, 4113, 999991, 999992, 999993, 4932],
            "species": [
                "Solanum lycopersicum",
                "Solanum lycopersicum",
                "Solanum lycopersicum",
                "Solanum tuberosum",
                "Solanum lycopersicum",
                "Tomato",
                "Brassica oleracea",
                "Saccharomyces cerevisiae",
            ],
            "catalogue": [True, False, True, True, False, False, False, False],
            "appended": [True, True, False, False, True, True, True, True],
            "source_group": ["plants"] * 7 + ["fungi"],
            "uniref_hit": [True] * 8,
            "uhgp90_hit": [True, True, True, True, False, False, False, False],
        }
    )
    for rank in contribution.RANKS[:-1]:
        table[rank] = f"common {rank}"
    table["catalogue_only"] = table["catalogue"] & ~table["appended"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    return contribution.annotate_species(table, {4081, 4113})


def test_appended_precedence_counts_once_and_preserves_independent_baseline_support(
    food_evidence: pd.DataFrame,
) -> None:
    rows = foods.select_food_highlights(food_evidence, {4081: "Tomato", 4932: "Baker's yeast"})
    counts = rows.set_index("species_taxid")

    assert counts.loc[4081, ["catalogue_peptides", "appended_peptides"]].tolist() == [1, 2]
    assert not counts.loc[4081, "an_only_detected"]
    assert counts.loc[4932, ["catalogue_peptides", "appended_peptides"]].tolist() == [0, 1]
    assert counts.loc[4932, "an_only_detected"]


def test_eligibility_uses_only_explicit_taxids_not_names_or_plant_membership(
    food_evidence: pd.DataFrame,
) -> None:
    rows = foods.select_food_highlights(food_evidence, {4081: "Tomato", 4932: "Baker's yeast"})

    assert set(rows["species_taxid"]) == {4081, 4932}


def test_common_display_names_do_not_merge_species(food_evidence: pd.DataFrame) -> None:
    rows = foods.select_food_highlights(food_evidence, {4081: "Nightshade", 4113: "Nightshade"})

    assert rows.set_index("species_taxid")[["species", "food_name", "catalogue_peptides"]].to_dict(orient="index") == {
        4081: {"species": "Solanum lycopersicum", "food_name": "Nightshade", "catalogue_peptides": 1},
        4113: {"species": "Solanum tuberosum", "food_name": "Nightshade", "catalogue_peptides": 1},
    }


@pytest.mark.parametrize("n_taxa", [1, 3])
def test_long_food_labels_and_counts_fit_without_shrinking_or_bottom_drift(n_taxa: int) -> None:
    rows = pd.DataFrame(
        {
            "species_taxid": [4932, 4081, 4113],
            "species": ["Saccharomyces cerevisiae", "Solanum lycopersicum", "Solanum tuberosum"],
            "food_name": [
                "Baker's yeast associated with fermented cereal foods",
                "Tomato associated with cultivated garden nightshades",
                "Potato associated with edible underground tubers",
            ],
            "catalogue_peptides": [0, 123456789, 34567],
            "appended_peptides": [987654321, 234567890, 45678],
            "an_only_detected": [True, False, False],
        }
    )
    rows = rows.iloc[:n_taxa]
    label_pt = 5.0
    right_mm, bottom_mm = 175.0, 11.0
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        fig = Figure(figsize=(183 / 25.4, 120 / 25.4), dpi=144)
        canvas = FigureCanvasAgg(fig)
        ax, width_mm, height_mm = foods.add_food_inset(
            fig,
            rows,
            right_mm=right_mm,
            bottom_mm=bottom_mm,
            label_pt=label_pt,
            an_color="#b34a21",
        )
        fig.set_size_inches(183 / 25.4, 90 / 25.4)
        canvas.draw()
        renderer = canvas.get_renderer()
        pixels_per_mm = fig.dpi / 25.4
        inset_box = ax.get_window_extent(renderer)
        assert inset_box.x1 == pytest.approx(right_mm * pixels_per_mm)
        assert inset_box.y0 == pytest.approx(bottom_mm * pixels_per_mm)
        assert inset_box.width == pytest.approx(width_mm * pixels_per_mm)
        assert inset_box.height == pytest.approx(height_mm * pixels_per_mm)

        texts = [text for text in ax.texts if text.get_visible() and text.get_text().strip()]
        boxes = [text.get_window_extent(renderer) for text in texts]
        for text, box in zip(texts, boxes, strict=True):
            assert text.get_fontsize() == pytest.approx(label_pt)
            assert box.x0 >= inset_box.x0 - 1e-6, text.get_text()
            assert box.y0 >= inset_box.y0 - 1e-6, text.get_text()
            assert box.x1 <= inset_box.x1 + 1e-6, text.get_text()
            assert box.y1 <= inset_box.y1 + 1e-6, text.get_text()
        for first, second in combinations(boxes, 2):
            assert not first.overlaps(second), "Food labels, headers and count columns must remain readable"

        for row in rows.itertuples(index=False):
            labels = [text for text in texts if text.get_text().startswith(row.food_name)]
            assert len(labels) == 1, row.food_name
            assert ("*" in labels[0].get_text()) == row.an_only_detected

        number_texts = {
            int(text.get_text().replace(",", "")): text for text in texts if text.get_text().replace(",", "").isdigit()
        }
        assert Counter(
            int(text.get_text().replace(",", "")) for text in texts if text.get_text().replace(",", "").isdigit()
        ) == Counter(rows["catalogue_peptides"].tolist() + rows["appended_peptides"].tolist())

        last = rows.iloc[-1]
        last_label = next(text for text in texts if text.get_text().startswith(last["food_name"]))
        last_row = [last_label, number_texts[last["catalogue_peptides"]], number_texts[last["appended_peptides"]]]
        for text in last_row:
            assert text.get_window_extent(renderer).y0 == pytest.approx(bottom_mm * pixels_per_mm)
