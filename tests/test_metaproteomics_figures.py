import itertools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_hex, to_rgb

from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import figures

# Run counts for the design schematic; the panel keys them by the arm labels the violin uses.
_SCHEMATIC_RUNS = {label: 3 for _, label in figures.SIMILARITY_GROUPS}
# Share of its slot a left-column panel's ink must span vertically. The artwork rules put the
# target at 92%; the floor sits just under it so a panel that drifts is caught before a reader
# sees the band, without failing on a pixel of renderer rounding.
SLOT_FILL_FLOOR = 0.90
# A source partition for the composite builder: the slices sum to `rows`, which is what the
# provenance ring divides. Cohort-scale, not a small even cut, because the donut's ring is
# solved from what its labels cost in width and its height from the ring: short synthetic
# counts buy a wider ring and a taller donut than row c's real budget holds. Shared so a
# change to SOURCE_BREAKDOWN fails in one place.
_FUNNEL = {
    "rows": 3_141_116,
    "mapped": 2_370_601,
    "microbial": 2_226_000,
    "human": 144_000,
    "contaminant": 601,
    "unmatched": 770_515,
}
# Pooled search-yield counts for the composite builder, shaped like a real cohort: the
# augmented arm dwarfs the basis arm because a stool sample is mostly bacterial.
_YIELD = figures.SearchYield(
    standard_psms=240_000,
    augmented_basis_psms=250_000,
    augmented_prediction_psms=900_000,
    standard_classes=60_000,
    augmented_basis_classes=62_000,
    augmented_prediction_classes=180_000,
)


def _write_perrun_psm(search_root: Path, run: str, confirmed: list[str], background: list[str]) -> None:
    """Write one run's philosopher PSM table with the columns the confirmation filter reads."""
    rows = [
        {
            "Spectrum File": f"interact-{run}.pep.xml",
            "Peptide": peptide,
            "Protein": f"a|alphanovo_{index}|alphanovo_{index}",
        }
        for index, peptide in enumerate(confirmed, start=1)
    ]
    rows += [
        {"Spectrum File": f"interact-{run}.pep.xml", "Peptide": peptide, "Protein": "sp|ALBU_BOVIN|"}
        for peptide in background
    ]
    table = search_root / run / "stool" / "psm.tsv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table, sep="\t", index=False)


def _write_yield_arms(output_root: Path, runs: dict[str, dict[str, list[str]]]) -> None:
    """Write both additions arms' per-run PSM tables under an output root.

    ``runs`` maps a run to its ``standard``, ``basis`` and ``prediction`` peptide lists: the
    standard arm's rows are all background hits, the augmented arm mixes background and
    prediction-tagged rows.
    """
    standard_root = output_root.joinpath(*figures.HUMAN_STANDARD_SEARCH_DIR)
    augmented_root = output_root.joinpath(*figures.HUMAN_SEARCH_DIR)
    for run, peptides in runs.items():
        _write_perrun_psm(standard_root, run, confirmed=[], background=peptides["standard"])
        _write_perrun_psm(augmented_root, run, confirmed=peptides["prediction"], background=peptides["basis"])


def test_search_yield_counts_prediction_only_mass_equivalence_classes(tmp_path: Path) -> None:
    """An AlphaNovo peptide the basis already explains isobarically is not an addition.

    N and GG have the same nominal mass, so NPEPTIDEK and GGPEPTIDEK are one class: a
    prediction spelt the second way while the basis found the first must collapse into the
    basis class instead of being sold as a gain. The unrelated prediction stays one addition.
    """
    _write_yield_arms(
        tmp_path,
        {
            "run_a": {
                "standard": ["NPEPTIDEK", "AAAAKR"],
                "basis": ["NPEPTIDEK"],
                "prediction": ["GGPEPTIDEK", "WWWFYPK"],
            }
        },
    )

    pooled, per_run = figures._search_yield(tmp_path, {"run_a"})

    assert pooled.standard_psms == 2
    assert pooled.augmented_basis_psms == 1
    assert pooled.augmented_prediction_psms == 2
    assert pooled.standard_classes == 2
    assert pooled.augmented_basis_classes == 1
    assert pooled.augmented_prediction_classes == 1, "the isobaric respelling collapsed into the basis class"
    assert per_run.loc[0, "prediction_psms_standard"] == 0
    assert per_run.loc[0, "prediction_psms_augmented"] == 2


def test_search_yield_refuses_a_cohort_mismatch(tmp_path: Path) -> None:
    """A missing or extra searched run silently changes the comparison's denominator."""
    _write_yield_arms(
        tmp_path,
        {"run_a": {"standard": ["NPEPTIDEK"], "basis": ["NPEPTIDEK"], "prediction": ["WWWFYPK"]}},
    )

    with pytest.raises(AssertionError, match=r"missing.*run_b"):
        figures._search_yield(tmp_path, {"run_a", "run_b"})
    with pytest.raises(AssertionError, match=r"extra.*run_a"):
        figures._search_yield(tmp_path, set())


def test_search_yield_refuses_a_prediction_psm_in_the_basis_arm(tmp_path: Path) -> None:
    """The basis-only database holds no prediction, so a tagged PSM there is a wiring bug."""
    standard_root = tmp_path.joinpath(*figures.HUMAN_STANDARD_SEARCH_DIR)
    augmented_root = tmp_path.joinpath(*figures.HUMAN_SEARCH_DIR)
    _write_perrun_psm(standard_root, "run_a", confirmed=["WWWFYPK"], background=["NPEPTIDEK"])
    _write_perrun_psm(augmented_root, "run_a", confirmed=["WWWFYPK"], background=["NPEPTIDEK"])

    with pytest.raises(AssertionError, match="wiring bug"):
        figures._search_yield(tmp_path, {"run_a"})


def test_search_confirmation_keeps_only_same_run_confirmed_rows(tmp_path: Path) -> None:
    """A peptide confirmed in one run must not license the same peptide in another run.

    The pooled search cannot make that distinction at all for this cohort, which is the whole
    reason the per-run searches exist, so the join has to be on (sample, peptide) not peptide.
    """
    search_root = tmp_path / "perrun" / "preds"
    _write_perrun_psm(search_root, "RUN_A", confirmed=["PEPTIDEAK", "SHAREDPEPK"], background=["CONTAMPEPK"])
    _write_perrun_psm(search_root, "RUN_B", confirmed=["SHAREDPEPK"], background=[])
    pm = pd.DataFrame(
        {
            "sample": ["RUN_A", "RUN_A", "RUN_A", "RUN_B", "RUN_B"],
            "norm": ["PEPTIDEAK", "SHAREDPEPK", "UNSEENPEPK", "SHAREDPEPK", "PEPTIDEAK"],
            "microbial": [True, True, True, True, True],
        }
    )

    kept = figures._restrict_to_confirmed(pm, search_root)

    assert sorted(zip(kept["sample"], kept["norm"], strict=True)) == [
        ("RUN_A", "PEPTIDEAK"),
        ("RUN_A", "SHAREDPEPK"),
        ("RUN_B", "SHAREDPEPK"),
    ]


def test_search_confirmation_ignores_background_only_psms(tmp_path: Path) -> None:
    """A PSM on a contaminant confirms no prediction, so it must not retain a row."""
    search_root = tmp_path / "perrun" / "preds"
    _write_perrun_psm(search_root, "RUN_A", confirmed=["REALPEPTK"], background=["CONTAMPEPK"])
    pm = pd.DataFrame({"sample": ["RUN_A", "RUN_A"], "norm": ["REALPEPTK", "CONTAMPEPK"], "microbial": [True, True]})

    kept = figures._restrict_to_confirmed(pm, search_root)

    assert list(kept["norm"]) == ["REALPEPTK"]


def test_search_confirmation_fails_loudly_without_searches(tmp_path: Path) -> None:
    """A missing search root must raise rather than silently yielding unfiltered figures."""
    pm = pd.DataFrame({"sample": ["RUN_A"], "norm": ["PEPTIDEAK"], "microbial": [True]})

    with pytest.raises(AssertionError, match=r"no per-run preds psm\.tsv"):
        figures._restrict_to_confirmed(pm, tmp_path / "absent")


def test_search_confirmation_fails_loudly_when_a_run_was_never_searched(tmp_path: Path) -> None:
    """An unsearched run confirms nothing, so it would vanish and shrink the cohort in silence."""
    pm = pd.DataFrame(
        {
            "sample": ["RUN_A", "RUN_B"],
            "norm": ["PEPTIDEAK", "PEPTIDEBK"],
            "microbial": [True, True],
        }
    )
    searched = tmp_path / "RUN_A" / "stool"
    searched.mkdir(parents=True)
    pd.DataFrame(
        {
            "Spectrum File": ["interact-RUN_A.pep.xml"],
            "Peptide": ["PEPTIDEAK"],
            "Protein": ["a|alphanovo_1|alphanovo_1"],
        }
    ).to_csv(searched / "psm.tsv", sep="\t", index=False)

    with pytest.raises(AssertionError, match=r"RUN_B"):
        figures._restrict_to_confirmed(pm, tmp_path)


def test_lineage_loader_canonicalizes_versioned_genome_ids(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.tsv"
    pd.DataFrame(
        {
            "Genome": ["MGYG000002950.1"],
            "Lineage": [
                "d__Bacteria;p__Bacillota;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae;g__Blautia;s__Blautia_A"
            ],
        }
    ).to_csv(metadata, sep="\t", index=False)

    lineages = figures._load_lineages(metadata)

    assert lineages.loc[0, "Genome"] == "MGYG000002950"
    assert lineages.loc[0, "species"] == "Blautia_A"


def test_peptide_lca_requires_complete_metadata_for_every_matched_genome(tmp_path: Path) -> None:
    hits = tmp_path / "microbial_hits.tsv"
    pd.DataFrame(
        {
            "peptide": ["PEPTIDEA", "PEPTIDEA", "PEPTIDEB", "PEPTIDEB"],
            "protein_id": ["G1_001", "G2_001", "G1_002", "G3_001"],
        }
    ).to_csv(hits, sep="\t", index=False)
    lineages = pd.DataFrame(
        {
            "Genome": ["G1", "G2"],
            "domain": ["Bacteria", "Bacteria"],
            "phylum": ["Bacillota", "Bacillota"],
            "class": ["Clostridia", "Clostridia"],
            "order": ["Lachnospirales", "Lachnospirales"],
            "family": ["Lachnospiraceae", "Lachnospiraceae"],
            "genus": ["Blautia", "Blautia"],
            "species": ["Blautia_A", pd.NA],
        }
    )

    lca = figures._peptide_lca(hits, None, lineages).set_index("norm")

    assert lca.loc["PEPTIDEA", "genus"] == "Blautia"
    assert pd.isna(lca.loc["PEPTIDEA", "species"])
    assert lca.loc["PEPTIDEB", figures.RANKS].isna().all()


def test_peptide_lca_widens_a_rescued_peptide_by_its_bag_genomes(tmp_path: Path) -> None:
    """Bag-rescued genomes join the same LCA, so they can only make a peptide less specific.

    A rescue whose genomes are dropped or truncated would leave the peptide sitting at the
    depth its exact hits alone support, which reads as resolution the full match set denies.
    """
    exact_hits = tmp_path / "microbial_hits.tsv"
    pd.DataFrame({"peptide": ["PEPTIDEA"], "protein_id": ["G1_001"]}).to_csv(exact_hits, sep="\t", index=False)
    bag_hits = tmp_path / "microbial_bag_genome_hits.tsv"
    pd.DataFrame({"peptide": ["PEPTIDEA", "PEPTIDEB"], "genome": ["G2", "G1"]}).to_csv(bag_hits, sep="\t", index=False)
    lineages = pd.DataFrame(
        {
            "Genome": ["G1", "G2"],
            "domain": ["Bacteria", "Bacteria"],
            "phylum": ["Bacillota", "Bacillota"],
            "class": ["Clostridia", "Clostridia"],
            "order": ["Lachnospirales", "Lachnospirales"],
            "family": ["Lachnospiraceae", "Lachnospiraceae"],
            "genus": ["Blautia", "Roseburia"],
            "species": ["Blautia_A", "Roseburia_B"],
        }
    )

    exact_only = figures._peptide_lca(exact_hits, None, lineages).set_index("norm")
    with_bags = figures._peptide_lca(exact_hits, bag_hits, lineages).set_index("norm")

    assert exact_only.loc["PEPTIDEA", "species"] == "Blautia_A"
    assert with_bags.loc["PEPTIDEA", "family"] == "Lachnospiraceae"
    assert pd.isna(with_bags.loc["PEPTIDEA", "genus"]), "two genera cannot agree below family"
    assert with_bags.loc["PEPTIDEB", "species"] == "Blautia_A", "a bag-only peptide still resolves"


def test_peptide_lca_pools_genomes_across_spellings_of_one_normalized_peptide(tmp_path: Path) -> None:
    """Two raw spellings of one I/L-normalized peptide are one peptide, with one genome set.

    Grouped by raw spelling, each half would over-resolve its own LCA and the downstream
    joins on ``norm`` would then duplicate every prediction row that matched both spellings.
    """
    hits = tmp_path / "microbial_hits.tsv"
    pd.DataFrame(
        {
            "peptide": ["PEPTIDEL", "PEPTIDEI"],
            "protein_id": ["G1_001", "G2_001"],
        }
    ).to_csv(hits, sep="\t", index=False)
    lineages = pd.DataFrame(
        {
            "Genome": ["G1", "G2"],
            "domain": ["Bacteria", "Bacteria"],
            "phylum": ["Bacillota", "Bacillota"],
            "class": ["Clostridia", "Clostridia"],
            "order": ["Lachnospirales", "Lachnospirales"],
            "family": ["Lachnospiraceae", "Lachnospiraceae"],
            "genus": ["Blautia", "Roseburia"],
            "species": ["Blautia_A", "Roseburia_B"],
        }
    )

    lca = figures._peptide_lca(hits, None, lineages)

    assert list(lca["norm"]) == ["PEPTIDEI"], "one row per normalized peptide"
    row = lca.set_index("norm").loc["PEPTIDEI"]
    assert row["family"] == "Lachnospiraceae"
    assert pd.isna(row["genus"]), "the pooled genome set spans two genera"


def test_required_bag_hits_raises_when_the_fold_table_is_missing(tmp_path: Path) -> None:
    """A folded parquet with no hit table would silently count every rescue as unresolved."""
    folded = pd.DataFrame({"matched_by": ["exact", "bag"]})

    assert figures._required_bag_hits(tmp_path, pd.DataFrame({"matched_by": ["exact"]})) is None
    with pytest.raises(FileNotFoundError, match="bag-rescued"):
        figures._required_bag_hits(tmp_path, folded)


def test_set_jaccard_matches_peptide_overlap_definition() -> None:
    assert figures._set_jaccard({"A", "B"}, {"B", "C"}) == pytest.approx(1 / 3)
    assert figures._set_jaccard(set(), set()) == 1.0


def test_run_mean_jaccards_returns_per_run_means() -> None:
    similarity = pd.DataFrame(
        {
            "sample_a": ["A", "A", "B"],
            "sample_b": ["B", "C", "C"],
            "jaccard": [0.2, 0.4, 0.6],
        }
    )

    values = figures._run_mean_jaccards(similarity)

    assert values == pytest.approx([0.3, 0.4, 0.5])


def test_holm_adjust_preserves_original_order_and_monotonicity() -> None:
    adjusted = figures._holm_adjust(np.array([0.01, 0.04, 0.03, 0.002]))

    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.008])


def test_source_similarity_statistics_are_deterministic_and_run_level() -> None:
    rows = []
    values_by_group = {
        "Technical replicates": [0.8, 0.7, 0.9],
        "Workflow replicates": [0.3, 0.2, 0.4],
        "Inter-individual": [0.2, 0.1, 0.3],
        "Intra-individual": [0.28, 0.18, 0.38],
    }
    for group, values in values_by_group.items():
        for (sample_a, sample_b), jaccard in zip(
            [("A", "B"), ("A", "C"), ("B", "C")],
            values,
            strict=True,
        ):
            rows.append(
                {
                    "group": group,
                    "sample_a": f"{group}-{sample_a}",
                    "sample_b": f"{group}-{sample_b}",
                    "metric": "All search-confirmed peptides",
                    "jaccard": jaccard,
                }
            )
    similarity = pd.DataFrame(rows)

    first = figures._source_similarity_statistics(similarity)
    second = figures._source_similarity_statistics(similarity)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 3
    assert set(first["alternative"]) == {"group < technical"}
    assert set(first["n_group"]) == {3}
    assert set(first["n_technical"]) == {3}
    assert (first["difference"] < 0).all()
    assert first["p_raw"].between(0, 1).all()
    assert first["p_holm"].between(0, 1).all()
    assert "u_statistic" in first.columns


def test_source_similarity_statistics_require_technical_replicates() -> None:
    similarity = pd.DataFrame(
        {
            "group": ["Workflow replicates"],
            "sample_a": ["A"],
            "sample_b": ["B"],
            "metric": ["All search-confirmed peptides"],
            "jaccard": [0.3],
        }
    )

    with pytest.raises(ValueError, match="Technical replicates"):
        figures._source_similarity_statistics(similarity)


def test_source_similarity_rows_compare_samples_only_within_arms() -> None:
    rows = [
        ("TechnicalReplicates_1", "AAA", True, False, False, True),
        ("TechnicalReplicates_1", "BBB", False, False, False, True),
        ("TechnicalReplicates_2", "AAA", True, False, False, True),
        ("TechnicalReplicates_2", "CCC", False, False, False, True),
        ("TechnicalReplicates_3", "DDD", True, False, False, True),
        ("Interindividual_1", "EEE", True, False, False, True),
        ("20190412_QX8_JoMu_SA_DC_2000g_1", "FFF", True, False, False, True),
        ("20190412_QX8_JoMu_SA_DC_2000g_2", "GGG", True, False, False, True),
    ]
    pm = pd.DataFrame(
        rows,
        columns=["sample", "norm", "microbial", "human", "contaminant", "searchable"],
    )

    similarity = figures._source_similarity_rows(pm)

    assert len(similarity) == 3
    assert set(similarity["group"]) == {"Technical replicates"}
    assert set(similarity["metric"]) == {"All search-confirmed peptides"}
    assert set(zip(similarity["sample_a"], similarity["sample_b"], strict=True)) == {
        ("TechnicalReplicates_1", "TechnicalReplicates_2"),
        ("TechnicalReplicates_1", "TechnicalReplicates_3"),
        ("TechnicalReplicates_2", "TechnicalReplicates_3"),
    }
    all_peptides = similarity[
        (similarity["metric"] == "All search-confirmed peptides")
        & (similarity["sample_a"] == "TechnicalReplicates_1")
        & (similarity["sample_b"] == "TechnicalReplicates_2")
    ]["jaccard"].item()
    assert all_peptides == pytest.approx(1 / 3)


def test_composite_dimensions_come_from_shared_manuscript_presets() -> None:
    """The width is the shared page measure and the solved height stays under the ceiling."""
    assert plot_settings.preset_sizes["1"] == figures.DOUBLE_COLUMN_MM
    assert figures.OVERVIEW_HEIGHT_MM <= figures.MAX_FIGURE_HEIGHT_MM
    assert figures.mm_to_inches(25.4) == pytest.approx(1.0)
    assert figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, figures.OVERVIEW_HEIGHT_MM) == pytest.approx(
        (plot_settings.preset_sizes["1"] / 25.4, figures.OVERVIEW_HEIGHT_MM / 25.4)
    )


def test_tree_children_sum_to_the_rows_that_reach_the_next_rank() -> None:
    """Lineages stopping at a parent's rank have no child, so a parent is an upper bound."""
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 6 + ["Bacteroidota", None],
            "genus": ["Blautia_A"] * 4 + ["Roseburia", None, "Bacteroides", None],
            "species": ["Blautia_A wexlerae", "Blautia_A faecis", "Blautia_A luti", None, None, None, None, None],
        }
    )
    hub = figures._build_taxonomy_tree(micro)

    assert hub.n_rows == 7, "rows without a phylum never enter the tree"
    for node in figures._walk_tree(hub):
        if not node.children:
            continue
        drawn = sum(child.n_rows for child in node.children)
        assert drawn <= node.n_rows
        if node.rank == "root":
            assert drawn == node.n_rows
    phylum = hub.children[0]
    assert phylum.n_rows == 6
    assert sum(child.n_rows for child in phylum.children) == 5


def _wedge_frame(ranks: list[str], counts: list[int]) -> pd.DataFrame:
    """A donut summary shaped like the real ones, carrying the display strings it will draw.

    `_wedge_label` reads the frame's own strings rather than formatting a rank, because panel c
    would otherwise print "cRAP" as "Crap". A fixture that omits them measures nothing.
    """
    total = sum(counts)
    return pd.DataFrame(
        {
            "deepest_lca_rank": ranks,
            "n_peptides": counts,
            "percent": [100.0 * count / total for count in counts],
            "display": [rank.capitalize() for rank in ranks],
            "count_text": [f"{count:,}" for count in counts],
            "percent_text": [f"{100.0 * count / total:.1f}%" for count in counts],
        }
    )


def _synthetic_overview_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames shaped like the real inputs, with the longest GTDB names the tree has to fit."""
    similarity = pd.DataFrame(
        [
            {"group": group, "metric": "All search-confirmed peptides", "jaccard": value}
            for value in (0.5, 0.4)
            for _, group in figures.SIMILARITY_GROUPS
        ]
    )
    comparison = [label for _, label in figures.SIMILARITY_GROUPS[1:]]
    statistics = pd.DataFrame({"group": comparison, "p_holm": [2e-6] * len(comparison)})
    specificity = _wedge_frame(
        [*figures.TAXONOMY_SPECIFICITY_RANKS, "unresolved"],
        [80, 40, 20, 10, 8, 6, 4, 2],
    )
    phyla = [f"Verrucomicrobiota_{index}" for index in range(figures.TREE_CAPS["phylum"] + 2)]
    rows = []
    for phylum in phyla:
        for genus_index in range(figures.TREE_CAPS["genus"] + 1):
            genus = f"Faecalibacterium_{genus_index}"
            for species_index in range(figures.TREE_CAPS["species"] + 1):
                rows += [
                    {
                        "phylum": phylum,
                        "genus": genus,
                        "species": f"{genus} thetaiotaomicron_{species_index}",
                    }
                ] * (10 - species_index)
    micro = pd.DataFrame(rows)
    return similarity, statistics, specificity, micro


def _drawn_texts(ax: mpl.axes.Axes) -> list[mpl.text.Text]:
    return [text for text in ax.texts if text.get_text().strip()]


def _ink_extent(png: Path) -> tuple[float, float, float, float]:
    """Bounding box of everything drawn in a PNG, as fractions of its canvas."""
    pixels = plt.imread(png)[..., :3]
    ink = pixels.min(axis=2) < 0.98
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    height, width = ink.shape
    return (cols[0] / width, rows[0] / height, cols[-1] / width, rows[-1] / height)


def _label_ink(fig: mpl.figure.Figure) -> list[tuple[str, int, int, np.ndarray]]:
    """Render every drawn label on its own and return ``(text, x0, y0, ink mask)`` for each.

    Rotated radial labels make an axis-aligned bounding box a poor proxy: two rim labels a few
    degrees apart have overlapping boxes and disjoint ink. Rendering each artist alone onto its
    own Agg buffer answers the only question that matters, whether their glyphs share a pixel.

    Ticks the locator placed outside the view interval are skipped: matplotlib does not draw
    them, but they are still live Text artists parked wherever their data value falls. An
    annotation's leader is skipped too -- ``Annotation.draw`` strokes the arrow as well as the
    glyphs, and a 0.4 pt hairline crossing the gap to its own wedge is what a leader is for.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = int(renderer.width), int(renderer.height)
    parked = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not low <= tick.get_loc() <= high:
                    parked.update({id(tick.label1), id(tick.label2)})

    drawn = []
    for text in fig.findobj(mpl.text.Text):
        if id(text) in parked or not text.get_visible() or not text.get_text().strip():
            continue
        leader = getattr(text, "arrow_patch", None)
        if leader is not None:
            leader.set_visible(False)
        alone = RendererAgg(width, height, fig.dpi)
        text.draw(alone)
        if leader is not None:
            leader.set_visible(True)
        mask = np.asarray(alone.buffer_rgba())[..., 3] > 0
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if rows.size:
            drawn.append(
                (text.get_text(), int(cols[0]), int(rows[0]), mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
            )
    return drawn


def _colliding_labels(fig: mpl.figure.Figure) -> list[tuple[str, str]]:
    """Every pair of drawn labels whose glyphs share at least one pixel."""
    labels = _label_ink(fig)
    collisions = []
    for index, (left_text, left_x, left_y, left_mask) in enumerate(labels):
        for right_text, right_x, right_y, right_mask in labels[index + 1 :]:
            y0, y1 = max(left_y, right_y), min(left_y + left_mask.shape[0], right_y + right_mask.shape[0])
            x0, x1 = max(left_x, right_x), min(left_x + left_mask.shape[1], right_x + right_mask.shape[1])
            if y0 >= y1 or x0 >= x1:
                continue
            left_ink = left_mask[y0 - left_y : y1 - left_y, x0 - left_x : x1 - left_x]
            right_ink = right_mask[y0 - right_y : y1 - right_y, x0 - right_x : x1 - right_x]
            if (left_ink & right_ink).any():
                collisions.append((left_text, right_text))
    return collisions


def test_taxonomy_overview_keeps_every_authored_label_on_the_canvas() -> None:
    """The measured label scale is the only thing keeping the rim labels off the page edge."""
    similarity, statistics, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _YIELD,
        similarity,
        statistics,
        specificity,
        micro,
        _FUNNEL,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.get_size_inches() * fig.dpi
    polar = [ax for ax in fig.axes if ax.name == "polar"]
    assert len(polar) == 1
    authored = _drawn_texts(polar[0]) + list(fig.texts)
    assert len(authored) > len(figures.TREE_RANKS)
    for text in authored:
        box = text.get_window_extent(renderer)
        assert box.x0 >= 0, text.get_text()
        assert box.y0 >= 0, text.get_text()
        assert box.x1 <= width, text.get_text()
        assert box.y1 <= height, text.get_text()
    plt.close(fig)


def test_composite_letters_every_panel() -> None:
    """The caption references panels by letter, so all six must be drawn."""
    similarity, statistics, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _YIELD,
        similarity,
        statistics,
        specificity,
        micro,
        _FUNNEL,
    )

    expected = {"a", "b", "c", "d", "e", "f"}
    letters = [text.get_text() for text in fig.texts if text.get_text() in expected]
    assert sorted(letters) == sorted(expected)
    assert all(text.get_fontweight() == "bold" for text in fig.texts if text.get_text() in expected)
    plt.close(fig)


def test_both_columns_span_the_canvas_with_no_dead_strip() -> None:
    """Every millimetre of canvas height belongs to a column, and the columns are equal.

    The left column is three tiled panels. The right is the disc between its title band and the
    key strip. Both run the full height, so they start and end on the same lines. This is the
    whole reason the column is solved rather than placed: three hand-tuned boxes leave a dead
    strip under the donut, which is what the composite used to show.
    """
    _, _, specificity, _ = _synthetic_overview_frames()

    slots = figures._overview_slots(specificity, figures._provenance_summary(_FUNNEL))
    strip = figures.OVERVIEW_STRIP_MM / figures.OVERVIEW_HEIGHT_MM
    tree_bottom, tree_height = figures.OVERVIEW_TREE_BOX[1], figures.OVERVIEW_TREE_BOX[3]

    assert sum(height for _, height in slots.values()) == pytest.approx(1.0, abs=1e-12)
    edges = sorted((bottom, bottom + height) for bottom, height in slots.values())
    assert edges[0][0] == pytest.approx(0.0, abs=1e-12)
    assert edges[-1][1] == pytest.approx(1.0, abs=1e-12)
    for lower, upper in itertools.pairwise(edges):
        assert lower[1] == pytest.approx(upper[0], abs=1e-12)
    # The tree spends both the strip and its own title band out of its height, not out of the
    # page: taking them from the page would make the disc height-bound and shrink it.
    title = figures.OVERVIEW_TITLE_MM / figures.OVERVIEW_HEIGHT_MM
    assert tree_bottom == pytest.approx(strip, abs=1e-12)
    assert tree_bottom + tree_height + title == pytest.approx(1.0, abs=1e-12)


def test_every_panel_draws_inside_its_own_slot() -> None:
    """The slots have no gap between them, so an overrun lands on a neighbour's content."""
    similarity, statistics, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _YIELD,
        similarity,
        statistics,
        specificity,
        micro,
        _FUNNEL,
    )

    renderer = fig.canvas.get_renderer()
    slots = figures._overview_slots(specificity, figures._provenance_summary(_FUNNEL))
    # The builder adds the left column first, in slot order with row b's pair side by side;
    # the donut's equal-aspect box is shrunk from the rectangle it was given, so it cannot be
    # found by matching that rectangle.
    panel_slots = {**slots, "yield": slots["similarity"]}
    panels = ("schematic", "yield", "similarity", "specificity")
    for name, ax in zip(panels, fig.axes, strict=False):
        drawn = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bottom, height = panel_slots[name]
        assert drawn.y0 >= bottom - 1e-9, name
        assert drawn.y1 <= bottom + height + 1e-9, name
    plt.close(fig)


def test_left_column_panels_fill_the_slots_they_were_given() -> None:
    """A panel shorter than the space it was given leaves dead page, because the column is tiled.

    The donut used to be sized by a constant y limit 40% over what its label column needs, so
    it printed an empty band above the ring. Its height is now solved from that column, and
    this is what keeps every panel's own content filling the space it was allotted.

    Measured against the BOX each panel was given, not its slot: a slot also holds the bands the
    panel draws outside its axes -- its title, the violin's wrapped arm names -- and in row c it
    holds a second ring whose key makes the row taller than the donut. Charging either to the
    axes would report dead page exactly where the page is busiest.
    """
    similarity, statistics, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _YIELD,
        similarity,
        statistics,
        specificity,
        micro,
        _FUNNEL,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = int(renderer.width), int(renderer.height)
    provenance = figures._provenance_summary(_FUNNEL)
    slots = figures._overview_slots(specificity, provenance)
    boxes = figures._overview_column_boxes(slots, specificity, provenance)
    for (name, (_, _, _, box_height)), ax in zip(boxes.items(), fig.axes, strict=False):
        alone = RendererAgg(width, height, fig.dpi)
        ax.draw(alone)
        ink = np.asarray(alone.buffer_rgba())[..., 3] > 0
        rows = np.flatnonzero(ink.any(axis=1))
        filled = (rows[-1] - rows[0]) / (box_height * height)
        assert filled >= SLOT_FILL_FLOOR, f"{name} fills {filled:.1%} of its box"
    plt.close(fig)


def test_composite_draws_no_two_labels_on_top_of_each_other() -> None:
    """Overlapping glyphs are unreadable and no amount of bounding-box slack detects them.

    The composite packs rim labels against the tree's furniture, and the pair that collided
    overlapped by a couple of dozen pixels: too little to see in a thumbnail, enough to make
    a species name unreadable at print size.
    """
    similarity, statistics, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _YIELD,
        similarity,
        statistics,
        specificity,
        micro,
        _FUNNEL,
    )

    assert _colliding_labels(fig) == []
    plt.close(fig)


def test_depth_ramp_and_clade_palette_share_no_colour() -> None:
    """One colour must not mean a taxonomic depth in panel c and a phylum in panel d.

    Both schemes used to be drawn from the same qualitative palette, so four of the tree's five
    phylum hues were also LCA-depth wedges. Depth is ordered and takes a sequential ramp; clades
    are unordered and take the qualitative palette. Grey is excluded on purpose: it belongs to
    neither scheme and means "no named category" in both.
    """
    summary = pd.DataFrame({"deepest_lca_rank": [*figures.TAXONOMY_SPECIFICITY_RANKS, "unresolved"]})
    depth = set(figures._specificity_colors(summary))
    palette = figures.BasePalettes.get("qualitative", n=max(figures.TREE_PHYLUM_COLOR_INDICES) + 1)
    clades = {to_hex(palette[index]) for index in figures.TREE_PHYLUM_COLOR_INDICES}
    neutral = {to_hex(plot_settings.na_color), figures.TREE_POOLED_FILL}

    assert len(depth) == len(figures.TAXONOMY_SPECIFICITY_RANKS) + 1
    assert (depth - neutral) & clades == set()
    assert clades & neutral == set()


def test_every_rim_label_carries_its_own_count() -> None:
    """Bars are log-scaled, so the count has to be readable without measuring the bar."""
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 102,
            "genus": ["Blautia_A"] * 100 + ["Sliver", "Sliver_B"],
            "species": ["Blautia_A wexlerae_A"] * 100 + [None, None],
        }
    )

    leaves = figures._tree_leaves(figures._build_taxonomy_tree(micro))
    labels = [figures._tree_leaf_label(leaf) for leaf in leaves]

    assert "B. wexlerae A · 100" in labels
    assert "2 more genera · 2" in labels
    assert all(" · " in label for label in labels)


def test_tree_label_scale_shrinks_the_rings_when_the_names_are_long() -> None:
    """A narrower panel spends a larger share of its radius on the same millimetres of text."""
    _, _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)
    leaves = figures._tree_leaves(root)

    scales = []
    for height_mm in (figures.OVERVIEW_HEIGHT_MM, figures.OVERVIEW_HEIGHT_MM / 2):
        fig = plt.figure(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, height_mm))
        ax = fig.add_axes(figures.OVERVIEW_TREE_BOX, projection="polar")
        ax.set_rlim(0, 1.0)
        scales.append(figures._tree_label_scale(ax, leaves, plot_settings.font_sizes["small"]))
        plt.close(fig)

    assert 0.0 < scales[1] < scales[0]


def test_tree_caps_named_children_and_names_the_pooled_remainder() -> None:
    micro = pd.DataFrame(
        {
            "phylum": [f"phylum{index // 2}" for index in range(2 * (figures.TREE_CAPS["phylum"] + 3))],
            "genus": [None] * 2 * (figures.TREE_CAPS["phylum"] + 3),
            "species": [None] * 2 * (figures.TREE_CAPS["phylum"] + 3),
        }
    )

    hub = figures._build_taxonomy_tree(micro)

    named = [node for node in hub.children if not node.pooled]
    pooled = [node for node in hub.children if node.pooled]
    assert len(named) == figures.TREE_CAPS["phylum"]
    assert [node.name for node in pooled] == ["3 more phyla"]
    assert pooled[0].n_rows == 6


def test_tree_drops_children_below_the_parent_share_floor_into_the_pool() -> None:
    """A taxon carrying a handful of rows must not claim an angular slot and a rim label."""
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 102,
            "genus": ["Blautia_A"] * 100 + ["Sliver", "Sliver_B"],
            "species": [None] * 102,
        }
    )

    hub = figures._build_taxonomy_tree(micro)

    genera = hub.children[0].children
    assert [(node.name, node.n_rows, node.pooled) for node in genera] == [
        ("Blautia_A", 100, False),
        ("2 more genera", 2, True),
    ]


def test_tree_names_a_lone_leftover_rather_than_pooling_it() -> None:
    """A pool of one spends a rim label saying only that something exists.

    "1 more species" reads as a defect beside its named siblings, and the slot costs the same
    as naming the taxon does. The share floor still applies -- the taxon is under it, which is
    why it was not named in the first place -- so this is about how the leftover is drawn.
    """
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 101,
            "genus": ["Blautia_A"] * 100 + ["Sliver"],
            "species": [None] * 101,
        }
    )

    hub = figures._build_taxonomy_tree(micro)

    genera = hub.children[0].children
    assert [(node.name, node.n_rows, node.pooled) for node in genera] == [
        ("Blautia_A", 100, False),
        ("Sliver", 1, False),
    ]


def test_tree_leaves_take_equal_slots_inside_the_ring_gap() -> None:
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A", "Bacteroidota"],
            "genus": ["Blautia_A", "Bacteroides"],
            "species": ["Blautia_A wexlerae", "Bacteroides uniformis"],
        }
    )
    hub = figures._build_taxonomy_tree(micro)

    slot = figures._place_tree(hub, figures._tree_geometry(1.0))

    leaves = figures._tree_leaves(hub)
    assert slot == pytest.approx(np.deg2rad((360 - figures.TREE_GAP_DEG) / len(leaves)))
    gaps = np.diff(sorted(leaf.theta for leaf in leaves))
    assert gaps == pytest.approx([slot] * (len(leaves) - 1))
    span = max(leaf.theta for leaf in leaves) - min(leaf.theta for leaf in leaves)
    assert span <= np.deg2rad(360 - figures.TREE_GAP_DEG)


def test_tree_parents_sit_at_the_mean_angle_of_their_children() -> None:
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 2,
            "genus": ["Blautia_A"] * 2,
            "species": ["Blautia_A wexlerae", "Blautia_A faecis"],
        }
    )
    hub = figures._build_taxonomy_tree(micro)
    geometry = figures._tree_geometry(1.0)

    figures._place_tree(hub, geometry)

    genus = hub.children[0].children[0]
    assert genus.theta == pytest.approx(np.mean([child.theta for child in genus.children]))
    assert genus.radius == geometry.rings["genus"]
    assert hub.radius == geometry.rings["root"]


def test_tree_geometry_scales_every_radius_together() -> None:
    """The measured label scale has to move the rings, the bar track and the labels as one."""
    scaled = figures._tree_geometry(0.5)

    assert scaled.label_radius == pytest.approx(figures.TREE_LABEL_RADIUS * 0.5)
    assert scaled.bar_base == pytest.approx(figures.TREE_BAR_BASE * 0.5)
    assert scaled.bar_span == pytest.approx(figures.TREE_BAR_SPAN * 0.5)
    assert scaled.rings["species"] == pytest.approx(figures.TREE_RING_RADII["species"] * 0.5)


def test_source_funnel_partitions_hits_across_overlapping_sources() -> None:
    """The ring's slices must sum to the total, so an overlapping hit is counted once.

    Row 0 matches a microbial genome and a human protein; row 2 matches a human protein and a
    cRAP entry. Counting either twice would make the ring's shares add past 100%. Precedence
    gives row 0 to microbial and row 2 to cRAP -- a contaminant database flags a hit whatever
    organism its protein belongs to, and on the real cohort 714 of 716 cRAP hits are also
    human, so scoring human first would empty the slice.
    """
    pm = pd.DataFrame(
        {
            "microbial": [True, True, False, False],
            "human": [True, False, True, False],
            "contaminant": [False, False, True, False],
        }
    )

    funnel = figures._source_funnel(pm)

    assert funnel == {
        "rows": 4,
        "mapped": 3,
        "microbial": 2,
        "human": 0,
        "contaminant": 1,
        "unmatched": 1,
    }
    slices = [funnel[key] for key, _ in figures.SOURCE_BREAKDOWN]
    assert sum(slices) == funnel["rows"]


def test_taxonomy_specificity_assigns_each_distinct_peptide_to_deepest_lca() -> None:
    rows = []
    for deepest_rank in [*figures.TAXONOMY_SPECIFICITY_RANKS, "unresolved"]:
        row = {"norm": deepest_rank, **dict.fromkeys(figures.RANKS, pd.NA)}
        if deepest_rank != "unresolved":
            deepest_index = figures.RANKS.index(deepest_rank)
            for rank in figures.RANKS[: deepest_index + 1]:
                row[rank] = f"{rank}-taxon"
        rows.append(row)
    rows.append(rows[0].copy())
    second_species = rows[0].copy()
    second_species["norm"] = "second-species-peptide"
    rows.append(second_species)

    summary = figures._taxonomy_specificity_summary(pd.DataFrame(rows))

    assert summary["deepest_lca_rank"].tolist() == [
        *figures.TAXONOMY_SPECIFICITY_RANKS,
        "unresolved",
    ]
    assert summary["label"].tolist()[0] == "Species-level LCA"
    assert summary["n_peptides"].tolist() == [2, 1, 1, 1, 1, 1, 1, 1]
    assert summary["n_peptides"].sum() == 9
    assert summary.loc[0, "percent"] == pytest.approx(200 / 9)
    assert summary["percent"].sum() == pytest.approx(100)


def test_spread_descending_separates_only_the_crowded_labels() -> None:
    assert figures._spread_descending([1.0, 0.2, -0.9], min_gap=0.5, limit=10.0) == [1.0, 0.2, -0.9]
    assert figures._spread_descending([1.0, 0.9, 0.85], min_gap=0.5, limit=10.0) == [1.0, 0.5, 0.0]


def test_spread_descending_leaves_a_column_that_already_fits() -> None:
    """Clamping is minimal movement: a column inside the axes must not be nudged at all."""
    assert figures._spread_descending([1.0, 0.95, 0.9], min_gap=0.5, limit=1.0) == [1.0, 0.5, 0.0]


def test_spread_descending_pulls_an_overflowing_column_back_inside() -> None:
    """Spreading only moves labels down, so a low column ran its last label off the bottom."""
    below = figures._spread_descending([-0.5, -0.6, -0.7], min_gap=0.5, limit=1.0)

    assert below == [0.0, -0.5, -1.0], "the block shifts up as one piece, keeping its gaps"
    assert min(below) >= -1.0

    above = figures._spread_descending([1.5, 1.4, 1.3], min_gap=0.5, limit=1.0)

    assert above == [1.0, 0.5, 0.0], "a column starting above the limit is pulled down"
    assert max(above) <= 1.0


def test_spread_descending_fails_loudly_when_the_column_cannot_fit() -> None:
    """Silently clipping a label is worse than refusing to draw the panel."""
    with pytest.raises(AssertionError, match="more than the"):
        figures._spread_descending([1.0, 0.9, 0.8, 0.7], min_gap=0.5, limit=0.5)


def test_adjacent_wedge_labels_never_overlap_in_their_column() -> None:
    """Neighbouring wedges put their natural labels on top of each other; slivers worst."""
    summary = _wedge_frame(["species", "genus", "family", "unresolved"], [50, 47, 2, 1])
    geometry = figures._wedge_geometry(summary)
    columns = figures._wedge_label_columns(summary, geometry.min_gap)

    assert sum(len(entries) for entries in columns.values()) == len(summary)
    for entries in columns.values():
        ys = sorted((entry["label_y"] for entry in entries), reverse=True)
        gaps = [a - b for a, b in itertools.pairwise(ys)]
        assert all(gap >= geometry.min_gap - 1e-9 for gap in gaps)
    # The gap is a measured clearance, not a constant: it has to outrun the label it separates.
    _, block_mm = figures._text_extent_mm(
        figures._wedge_label(next(summary.itertuples(index=False))),
        figures.BODY_PT,
        figures.WEDGE_LABEL_LINESPACING,
    )
    assert geometry.min_gap * geometry.ring_mm > block_mm


def test_species_dot_area_grows_with_count_and_fits_its_cell() -> None:
    """A dot wider than its column overlaps its neighbour and stops being a per-cell reading.

    The log maps to the RADIUS, not the area: mapping it to the area compresses an already
    compressed scale and leaves 100 and 500 peptides differing by 15% of a diameter.
    """
    counts = np.array([1.0, 10.0, 100.0, 969.0])

    areas = figures._species_dot_areas(counts, 969.0)

    assert list(areas) == sorted(areas)
    assert np.sqrt(areas[0]) >= figures.SPECIES_DOT_RADIUS_MIN
    assert np.sqrt(areas[-1]) == pytest.approx(figures.SPECIES_DOT_RADIUS_MAX)
    # Radius scaling has to separate the crowded top of the range better than area scaling.
    radii = np.sqrt(areas)
    assert radii[2] / radii[3] < 0.85


def _synthetic_species_rows() -> pd.DataFrame:
    """Microbial rows across two arms, with more species than the panel draws."""
    rows = []
    samples = ["20181231_QX7_TechnicalReplicates_1", "20181231_QX7_TechnicalReplicates_2", "20190105_Qx7_Intra_1"]
    for index in range(figures.SPECIES_BY_SAMPLE_CAP + 4):
        species = f"Blautia_A sp{index:04d}"
        for sample in samples:
            # Rank by index so the cap keeps a known prefix; every peptide is distinct.
            rows.extend(
                {"sample": sample, "norm": f"{species}-{peptide}", "phylum": "Bacillota_A", "species": species}
                for peptide in range(figures.SPECIES_BY_SAMPLE_CAP + 4 - index)
            )
    # A species-unresolved row must not reach the matrix at all.
    rows.append({"sample": samples[0], "norm": "UNRESOLVED", "phylum": "Bacillota_A", "species": None})
    return pd.DataFrame(rows)


def test_species_columns_sum_to_each_run_species_resolved_total() -> None:
    """The drawn rows plus the pooled tail are the run's total, or the panel is a subset."""
    micro = _synthetic_species_rows()

    matrix, pooled, _, n_pooled = figures._species_by_sample_matrix(micro)

    resolved = micro[micro["species"].notna()]
    expected = resolved.drop_duplicates(["sample", "norm"]).groupby("sample").size()
    assert (matrix.sum(axis=0) + pooled).equals(expected[matrix.columns].rename(None))
    assert len(matrix) == figures.SPECIES_BY_SAMPLE_CAP
    assert n_pooled == 4


def test_species_rows_are_ordered_by_total_and_the_tail_is_pooled() -> None:
    """The cap keeps the species carrying most of the signal, not an arbitrary slice."""
    micro = _synthetic_species_rows()

    matrix, pooled, _, _ = figures._species_by_sample_matrix(micro)

    totals = matrix.sum(axis=1)
    assert list(totals) == sorted(totals, reverse=True)
    assert list(matrix.index) == [f"Blautia_A sp{index:04d}" for index in range(figures.SPECIES_BY_SAMPLE_CAP)]
    assert pooled.sum() > 0


def test_species_columns_are_grouped_into_arms_and_none_are_dropped() -> None:
    """A sample matching no arm would vanish from the panel without changing any total."""
    matrix, _, _, _ = figures._species_by_sample_matrix(_synthetic_species_rows())

    columns = figures._species_by_sample_columns(matrix)

    assert [arm for arm, _ in columns] == ["Technical replicates", "Intra-individual"]
    assert sorted(sample for _, samples in columns for sample in samples) == sorted(matrix.columns)


def test_species_columns_refuse_a_sample_that_matches_no_arm() -> None:
    """Silently dropping a column would leave the panel describing fewer runs than it says."""
    matrix, _, _, _ = figures._species_by_sample_matrix(_synthetic_species_rows())
    matrix["20190101_QX7_NotAnArm_1"] = 0

    with pytest.raises(AssertionError, match="match no arm"):
        figures._species_by_sample_columns(matrix)


def test_species_panel_draws_no_two_labels_on_top_of_each_other() -> None:
    """25 rows of binomials beside a phylum track and a colour bar is a tight left margin."""
    _, _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)

    fig, table = figures._species_by_sample_figure(_synthetic_species_rows(), root)

    assert _colliding_labels(fig) == []
    assert len(table) == figures.SPECIES_BY_SAMPLE_CAP + 1
    plt.close(fig)


def test_excluded_arms_are_dropped_from_every_figure() -> None:
    """Fractionation and single-specimen subsampling are not stool samples in their own right."""
    pm = pd.DataFrame(
        {
            "sample": [
                "20181231_QX7_TechnicalReplicates_1",
                "20190105_Qx7_OnePiece_FinestCut1",
                "20190412_QX8_JoMu_SA_DC_2000g_1",
                "20190412_QX8_JoMu_SA_DC_Super_1",
            ],
            "norm": ["AAA", "BBB", "CCC", "DDD"],
        }
    )

    kept = figures._drop_excluded_arms(pm)

    assert sorted(kept["sample"]) == ["20181231_QX7_TechnicalReplicates_1"]
    assert not any("_DC_" in sample for sample in kept["sample"])
    assert not any("OnePiece" in sample for sample in kept["sample"])


def test_excluded_arms_are_absent_from_the_similarity_arms() -> None:
    """SIMILARITY_GROUPS must follow EXCLUDED_ARMS rather than repeat the list."""
    similarity_labels = {label for _, label in figures.SIMILARITY_GROUPS}

    assert similarity_labels == {label for _, label in figures.EXPERIMENT_GROUPS} - figures.EXCLUDED_ARMS
    assert "One-piece dilution" not in similarity_labels
    assert "DC series" not in similarity_labels
    assert "Inter-individual" in similarity_labels


def test_matplotlib_publication_export_writes_editable_and_preview_files(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, 70))
    ax.plot([0, 1], [0, 1])

    paths = figures.export_matplotlib_publication_figure(
        fig,
        tmp_path / "composition_by_arm_nbt_single",
    )

    assert paths == {
        "pdf": tmp_path / "composition_by_arm_nbt_single.pdf",
        "svg": tmp_path / "composition_by_arm_nbt_single.svg",
        "png": tmp_path / "composition_by_arm_nbt_single.png",
    }
    assert all(path.stat().st_size > 0 for path in paths.values())
    assert "<text" in paths["svg"].read_text()


def test_matplotlib_publication_export_writes_the_preview_in_the_manuscript_font(tmp_path: Path) -> None:
    """A preview saved outside the manuscript rc context renders in a different, wider face.

    Text resolves ``sans-serif`` at draw time, so a preview written after the context exits is
    laid out on Arimo metrics and drawn in DejaVu Sans. That is what clipped the bar-key title
    in the screen preview while the journal PDF was intact.
    """
    fig, ax = plt.subplots(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, 70))
    ax.plot([0, 1], [0, 1])
    preview = tmp_path / "composition_by_arm.png"

    paths = figures.export_matplotlib_publication_figure(
        fig, tmp_path / "composition_by_arm_nbt_single", preview=preview
    )

    # Both files hold the same drawing, so their ink must span the same FRACTION of the canvas.
    # The tick labels are the only font-metric-dependent ink here, so a preview drawn in another
    # face lands its ink bounding box somewhere else.
    assert _ink_extent(preview) == pytest.approx(_ink_extent(paths["png"]), abs=0.005)


def test_row_c_panels_align_and_share_no_colour() -> None:
    """Row c's two panels sit on one line and may not share a hue.

    Panel d is a ladder, not a second donut, so there is no ring left to match -- but the two
    still have to read as one row, which means one centre line.

    Colour: the figure carries three schemes. The clades are qualitative hues, taxonomic depth
    is a sequential purple ramp, and provenance is a discrete pair of free hues at two tints.
    A fill shared between any two says the categories are the same when they answer different
    questions.
    """
    _, _, specificity, _ = _synthetic_overview_frames()
    provenance = figures._provenance_summary(_FUNNEL)
    slots = figures._overview_slots(specificity, provenance)
    row_c = figures._row_c_boxes(specificity, provenance)

    assert row_c["provenance"][0] + row_c["provenance"][1] < row_c["specificity"][0]

    ladder = figures._overview_column_boxes(slots, specificity, provenance)["specificity"]
    centre = figures._ring_centre(slots)
    assert ladder[1] + ladder[3] / 2 == pytest.approx(centre, abs=1e-12)

    provenance_fills = set(figures.SOURCE_RING_COLORS.values())
    depth = set(figures._specificity_colors(specificity))
    palette = figures.BasePalettes.get("qualitative", n=max(figures.TREE_PHYLUM_COLOR_INDICES) + 1)
    clades = {to_hex(palette[index]) for index in figures.TREE_PHYLUM_COLOR_INDICES}
    assert provenance_fills & depth == set()
    assert provenance_fills & clades == set()
    assert depth & clades == set()


def test_wedge_labels_form_straight_columns_with_a_leader_under_each() -> None:
    """A side's labels align at one x, and a leader joins each to the ring.

    Spreading moves a label off its wedge's height, so adjacency alone would mislabel the
    ring: the leader is the pointer. It must never show through the glyphs it points at,
    so every label paints an opaque halo and every leader draws beneath it.
    """
    provenance = figures._provenance_summary(_FUNNEL)
    fig = plt.figure(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, 40.0))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    figures._draw_wedge_donut(
        ax,
        provenance,
        [figures.SOURCE_RING_COLORS[key] for key in provenance["deepest_lca_rank"]],
        figures.OVERVIEW_PROVENANCE_MM,
        figures.SOURCE_START_ANGLE,
    )

    labels = [text for text in ax.texts if text.get_text().strip()]
    assert labels, "the donut labels every wedge"
    xs = {round(text.get_position()[0], 9) for text in labels}
    assert xs == {figures.WEDGE_LABEL_COLUMN_X, -figures.WEDGE_LABEL_COLUMN_X}
    assert len(ax.lines) == len(labels), "one leader per label"
    for text in labels:
        patch = text.get_bbox_patch()
        assert patch is not None, f"{text.get_text()!r} has no halo"
        assert to_hex(patch.get_facecolor()) == to_hex("white")
        assert text.get_zorder() > max(line.get_zorder() for line in ax.lines)
    plt.close(fig)


def test_no_wedge_label_or_leader_enters_the_ring() -> None:
    """Nothing a donut says may be drawn on top of the donut.

    Two ways it happens, and neither is visible from the anchor points. A label is a BOX with
    an opaque halo, so at the poles its inner corner swings back towards the rim. And a leader
    is a chord: between two points just outside the rim it dips inside once the angle it spans
    is wide enough, which is exactly what a label spread far from its wedge produces. Measured
    in ring radii, where the ring's outer edge is 1.
    """
    provenance = figures._provenance_summary(_FUNNEL)
    fig = plt.figure(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, 60.0))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    figures._draw_wedge_donut(
        ax,
        provenance,
        [figures.SOURCE_RING_COLORS[key] for key in provenance["deepest_lca_rank"]],
        figures.OVERVIEW_PROVENANCE_MM,
        figures.SOURCE_START_ANGLE,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = ax.transData.inverted()

    for text in ax.texts:
        box = text.get_window_extent(renderer)
        corners = ((box.x0, box.y0), (box.x1, box.y0), (box.x0, box.y1), (box.x1, box.y1))
        nearest = min(float(np.hypot(*inverse.transform(corner))) for corner in corners)
        assert nearest >= 1.0, f"{text.get_text()!r} reaches {nearest:.3f} of the radius"
    for line in ax.lines:
        nearest = min(float(np.hypot(x, y)) for x, y in line.get_xydata())
        assert nearest >= 1.0, f"a leader reaches {nearest:.3f} of the radius"
    plt.close(fig)


def test_resolution_ladder_nests_and_is_drawn_that_way() -> None:
    """The ladder's whole claim is containment, so the series has to be monotone.

    A peptide pinned to a species is also pinned to its genus and its domain, which is what the
    donut this replaced could not say. Cumulative counts make that structural: each rank holds
    every peptide the deeper ranks hold, so the bars can only shrink going down, and the step
    between two of them is exactly the count that stops in between.
    """
    _, _, specificity, _ = _synthetic_overview_frames()

    ladder = figures._resolution_ladder(specificity)

    assert list(ladder["deepest_lca_rank"]) == list(reversed(figures.TAXONOMY_SPECIFICITY_RANKS))
    resolved = list(ladder["resolved"])
    assert resolved == sorted(resolved, reverse=True), "a deeper rank cannot hold more peptides"
    assert list(ladder["share"]) == sorted(ladder["share"], reverse=True)
    # Each step down is the count whose deepest rank is the shallower of the pair.
    for shallow, deep in itertools.pairwise(ladder.itertuples(index=False)):
        assert shallow.resolved - deep.resolved == shallow.stops
    # The domain bar stops short of the total by exactly the unresolved peptides.
    total = int(specificity["n_peptides"].sum())
    unresolved = int(specificity.loc[specificity["deepest_lca_rank"] == "unresolved", "n_peptides"].iloc[0])
    assert total - int(ladder["resolved"].iloc[0]) == unresolved


def test_schematic_height_is_set_not_left_over() -> None:
    """The schematic is a diagram: its type does not grow with the space it is given.

    It used to be the column's sink, so every millimetre the violin and the donut did not
    want ended up in a four-row figure that could not use it -- 53.7 mm, the tallest panel
    on the page. Row c absorbs now, because a ladder's rows do spread. Feeding row c two
    different frames must therefore leave the schematic's slot untouched.
    """
    _, _, specificity, _ = _synthetic_overview_frames()
    provenance = figures._provenance_summary(_FUNNEL)
    thinner = specificity.iloc[:3].copy()
    slots = figures._overview_slots(specificity, provenance)
    assert slots["schematic"][1] == figures._overview_slots(thinner, provenance)["schematic"][1]
    assert slots["similarity"][1] == figures._overview_slots(thinner, provenance)["similarity"][1]
    span = figures.OVERVIEW_HEIGHT_MM * slots["specificity"][1]
    assert span >= figures._ring_band_mm(specificity, provenance)


def test_hub_text_stays_inside_the_root_disc() -> None:
    """The hub's type is at 5 pt, the artwork floor, so the disc must fit the text.

    A block that overruns cannot be shrunk to fit, and its widest line is the header, which
    sits at the top where the circle has least room. The collision harness elsewhere in this
    file compares text against text, so it reads clean while a header's ends cross the disc's
    own outline -- which is how this shipped once.
    """
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _YIELD, *_synthetic_overview_frames(), _FUNNEL)
    fig.canvas.draw()
    tree = next(ax for ax in fig.axes if ax.name == "polar")
    centre = np.asarray(tree.transData.transform((0.0, 0.0)))
    hub_circle = next(line for line in tree.lines if len(line.get_xydata()) == 361)
    radius = np.hypot(*(tree.transData.transform(hub_circle.get_xydata()) - centre).T).mean()
    text = next(t for t in tree.texts if "microbial PSMs" in t.get_text())
    box = text.get_window_extent(fig.canvas.get_renderer())
    corners = [(box.x0, box.y0), (box.x1, box.y0), (box.x0, box.y1), (box.x1, box.y1)]
    reach = max(float(np.hypot(*(np.asarray(corner) - centre))) for corner in corners)
    assert reach <= radius, f"the hub text reaches {reach / radius:.3f} of the disc radius"
    plt.close(fig)


def _cielab(hexes: list[str]) -> np.ndarray:
    """CIELAB coordinates for hex colours, D65, so distances are perceptual rather than RGB."""
    rgb = np.asarray([to_rgb(value) for value in hexes])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def test_ring_colours_are_perceptually_separated() -> None:
    """Panel c's slices must differ as colours, not as hex strings.

    Disjoint hex sets are what the neighbouring test asserts, and they are not enough: Human
    shipped as Microbial's light tint at 26 CIELAB units and read as the same green, while
    cRAP's tint sat 13 units from the ladder's palest bar in the panel next door. Both passed
    a set-difference check. Measure the distance instead.
    """
    ring = figures.SOURCE_RING_COLORS
    assert set(ring) == {key for key, _ in figures.SOURCE_BREAKDOWN}
    lab = _cielab(list(ring.values()))
    for i, j in itertools.combinations(range(len(ring)), 2):
        distance = float(np.linalg.norm(lab[i] - lab[j]))
        pair = f"{list(ring)[i]} vs {list(ring)[j]}"
        assert distance >= 30.0, f"{pair} differ by only {distance:.1f} CIELAB units"

    qualitative = [to_hex(colour) for colour in figures.BasePalettes.get("qualitative", n=9)]
    ramp = figures.BaseColormaps.get(figures.TAXONOMY_SPECIFICITY_CMAP)
    elsewhere = [qualitative[index] for index in figures.TREE_PHYLUM_COLOR_INDICES]
    elsewhere += [to_hex(ramp(v)) for v in np.linspace(*figures.TAXONOMY_SPECIFICITY_CLIP, len(figures.TREE_RANKS))]
    elsewhere += [figures.TREE_POOLED_FILL, figures.TREE_INK, "#ffffff"]
    other = _cielab(elsewhere)
    for key, coordinates in zip(ring, lab, strict=True):
        distances = np.linalg.norm(other - coordinates, axis=1)
        nearest = int(distances.argmin())
        assert distances[nearest] >= 20.0, (
            f"{key} is {distances[nearest]:.1f} CIELAB units from {elsewhere[nearest]} in another panel"
        )


def test_sankey_flows_conserve_rows_at_every_node() -> None:
    """A sankey's one claim is additivity, so every node must equal its inflows.

    The radial tree's bars are log and non-additive; the sankey exists to be the additive
    view. Each rank's grey sink holds exactly the rows whose lineage stops before it, so
    the column totals reproduce the resolution shares the composite's hub only states.
    """
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota"] * 5 + ["Bacteroidota"] * 2 + [None],
            "genus": ["Blautia"] * 3 + ["Faecalibacterium", None, "Bacteroides", None, None],
            "species": ["Blautia wexlerae", None, None, None, None, None, None, None],
        }
    )
    root = figures._build_taxonomy_tree(micro)

    columns, flows = figures._sankey_columns(micro, root)

    assert sum(node["rows"] for node in columns[1]) == len(micro)
    inflow: dict[str, int] = {}
    for flow in flows:
        inflow[flow["dst"]] = inflow.get(flow["dst"], 0) + flow["rows"]
    for column in columns[1:]:
        for node in column:
            assert inflow[node["key"]] == node["rows"], f"{node['key']} is not the sum of its inflows"
    # The phylum-rank sink is the unresolved rows; the genus-rank sink is what stops at phylum.
    assert inflow["stops:1"] == int(micro["phylum"].isna().sum())
    stops_at_phylum = int((micro["phylum"].notna() & micro["genus"].isna()).sum())
    assert inflow["stops:2"] == stops_at_phylum
