import itertools
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_hex, to_rgb

from alphanovo.utils.figures import colors as figure_colors
from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import figures

# Run counts for the design schematic; the panel keys them by the arm labels the violin uses.
_SCHEMATIC_RUNS = {label: 3 for _, label in figures.SIMILARITY_GROUPS}
# Share of its slot a left-column panel's ink must span vertically. The artwork rules put the
# target at 92%; the floor sits just under it so a panel that drifts is caught before a reader
# sees the band, without failing on a pixel of renderer rounding.
SLOT_FILL_FLOOR = 0.90
# Cohort-scale source partition for the composite builder.
_FUNNEL = {
    "rows": 3_141_116,
    "tree": 2_210_000,
    "microbial": 2_200_000,
    "phage": 316,
    "human": 140_000,
    "diet": 25_000,
    "fungi": 5_000,
    "eukaryota": 30_000,
    "contaminant": 285,
    "unmatched": 740_515,
}
assert sum(_FUNNEL[key] for key, _ in figures.SOURCE_BREAKDOWN) == _FUNNEL["rows"]
_ASSIGNMENTS = figures.SearchAssignments(
    an_minus=figures.SearchArmAssignments(
        spectra=figures.AssignmentPartition(basis=250_000, appended=0),
        sequences=figures.AssignmentPartition(basis=25_000, appended=0),
    ),
    an_plus=figures.SearchArmAssignments(
        spectra=figures.AssignmentPartition(basis=220_000, appended=900_000),
        sequences=figures.AssignmentPartition(basis=22_000, appended=90_000),
    ),
)
_ANALYSIS_IDENTITY = {"analysis": "frozen"}


def test_package_colors_keep_shared_palette_exports() -> None:
    assert figure_colors.__all__ == ["BaseColors", "BasePalettes"]
    assert not hasattr(figure_colors, "BaseColormaps")


def _write_perrun_psm(path: Path, run: str, appended: list[str], basis: list[str]) -> Path:
    """Write accepted assignments with the stable spectrum identifier used in production."""
    rows = []
    for index, peptide in enumerate(appended, start=1):
        rows.append(
            {
                "Spectrum File": f"interact-{run}.pep.xml",
                "Spectrum": f"{run}.{index}.{index}.2",
                "Peptide": peptide,
                "Protein": f"a|alphanovo_{index}|alphanovo_{index}",
            }
        )
    offset = len(rows)
    for index, peptide in enumerate(basis, start=1):
        rows.append(
            {
                "Spectrum File": f"interact-{run}.pep.xml",
                "Spectrum": f"{run}.{offset + index}.{offset + index}.2",
                "Peptide": peptide,
                "Protein": "sp|ALBU_BOVIN|",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def _write_pooled_search(
    output_root: Path,
    runs: list[str],
    appended: list[str],
    basis: list[str],
) -> dict[str, Path]:
    search_root = output_root / figures.POOLED_SUPPORT_SEARCH_RELATIVE
    psm = _write_perrun_psm(search_root / figures.EXPERIMENT_NAME / "psm.tsv", "pooled", appended, basis)
    filter_log = psm.with_name("filter.log")
    filter_log.write_text("filter complete\n")
    manifest = search_root / f"{figures.POOLED_SUPPORT_SPACE}.fp-manifest"
    manifest.write_text("".join(f"/raw/{run}.mzML\t{figures.EXPERIMENT_NAME}\t\tDDA\n" for run in runs))
    target_fasta = output_root / "verification" / "fasta" / f"{figures.POOLED_SUPPORT_SPACE}.faa"
    target_fasta.parent.mkdir(parents=True, exist_ok=True)
    target_fasta.write_text(">a|alphanovo_1|alphanovo_1\nPEPTIDEK\n")
    search_database = target_fasta.with_name(f"decoys-{figures.POOLED_SUPPORT_SPACE}.fas")
    search_database.write_text(">a|alphanovo_1|alphanovo_1\nPEPTIDEK\n")
    workflow = search_root / f"{figures.POOLED_SUPPORT_SPACE}.workflow"
    workflow.write_text(f"database.db-path={search_database}\n")
    return {
        "target_fasta": target_fasta,
        "manifest": manifest,
        "workflow": workflow,
        "psm": psm,
        "filter_log": filter_log,
        "search_database": search_database,
    }


def _bind_searches(
    monkeypatch: pytest.MonkeyPatch,
    paths_by_arm: dict[str, dict[str, Path]],
) -> None:
    def reader(
        _output_root: Path,
        arm: str,
        *,
        require_current_producer: bool,
        analysis_identity: dict,
    ) -> dict[str, SimpleNamespace]:
        assert not require_current_producer
        assert analysis_identity is _ANALYSIS_IDENTITY
        paths = paths_by_arm[arm]
        return {
            run: SimpleNamespace(
                run=run,
                arm=arm,
                psm_path=path,
                search_fasta_path=path.with_suffix(".faa"),
                completion={},
            )
            for run, path in paths.items()
        }

    monkeypatch.setattr(figures, "validated_run_searches", reader)


def test_search_assignment_comparison_counts_both_arms_and_distinct_normalized_sequences(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standard = {
        "run_a": _write_perrun_psm(
            tmp_path / "standard" / "run_a" / "psm.tsv",
            "run_a",
            appended=[],
            basis=["PEPTIDEK", "ILPEPTIDEK"],
        ),
        "run_b": _write_perrun_psm(
            tmp_path / "standard" / "run_b" / "psm.tsv",
            "run_b",
            appended=[],
            basis=["PEPTIDEK"],
        ),
    }
    augmented = {
        "run_a": _write_perrun_psm(
            tmp_path / "augmented" / "run_a" / "psm.tsv",
            "run_a",
            appended=["NOVELILK"],
            basis=["HOSTPEPK"],
        ),
        "run_b": _write_perrun_psm(
            tmp_path / "augmented" / "run_b" / "psm.tsv",
            "run_b",
            appended=["NOVELLLK"],
            basis=["HOSTPEPK", "NOVELLLK"],
        ),
    }
    augmented_run_a = pd.read_csv(augmented["run_a"], sep="\t")
    augmented_run_a.loc[len(augmented_run_a)] = {
        "Spectrum File": "interact-run_a.pep.xml",
        "Spectrum": "run_a.999.999.2",
        "Peptide": "DECOYPEPK",
        "Protein": "rev_a|alphanovo_999|alphanovo_999",
    }
    augmented_run_a.to_csv(augmented["run_a"], sep="\t", index=False)
    _bind_searches(
        monkeypatch,
        {
            figures.UHGP90_STANDARD_SEARCH_ARM: standard,
            figures.UHGP90_SEARCH_ARM: augmented,
        },
    )

    pooled, per_run = figures._search_assignment_comparison(
        tmp_path,
        {"run_a", "run_b"},
        _ANALYSIS_IDENTITY,
    )

    assert pooled.an_minus.spectra == figures.AssignmentPartition(basis=3, appended=0)
    assert pooled.an_minus.sequences == figures.AssignmentPartition(basis=2, appended=0)
    assert pooled.an_plus.spectra == figures.AssignmentPartition(basis=3, appended=2)
    assert pooled.an_plus.sequences == figures.AssignmentPartition(basis=1, appended=1)
    assert set(per_run["arm"]) == {"AN-", "AN+"}
    assert per_run.loc[per_run["arm"].eq("AN-"), "appended_spectra"].eq(0).all()
    assert per_run["spectrum_identifier"].eq("Spectrum").all()
    assert per_run["decoy_rows_excluded"].sum() == 1


def test_search_assignment_comparison_rejects_duplicate_accepted_spectra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standard = _write_perrun_psm(tmp_path / "standard" / "psm.tsv", "run_a", [], ["HOSTPEPK"])
    augmented = _write_perrun_psm(tmp_path / "augmented" / "psm.tsv", "run_a", ["PEPTIDEK"], ["HOSTPEPK"])
    frame = pd.read_csv(augmented, sep="\t")
    frame.loc[1, "Spectrum"] = frame.loc[0, "Spectrum"]
    frame.to_csv(augmented, sep="\t", index=False)
    _bind_searches(
        monkeypatch,
        {
            figures.UHGP90_STANDARD_SEARCH_ARM: {"run_a": standard},
            figures.UHGP90_SEARCH_ARM: {"run_a": augmented},
        },
    )

    with pytest.raises(ValueError, match="duplicate accepted assignment"):
        figures._search_assignment_comparison(tmp_path, {"run_a"}, _ANALYSIS_IDENTITY)


def test_search_assignment_comparison_falls_back_to_accepted_rows_without_identifiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = {}
    for arm, appended in (
        (figures.UHGP90_STANDARD_SEARCH_ARM, []),
        (figures.UHGP90_SEARCH_ARM, ["NOVELPEPK"]),
    ):
        psm = _write_perrun_psm(tmp_path / arm / "psm.tsv", "run_a", appended, ["HOSTPEPK"])
        frame = pd.read_csv(psm, sep="\t").drop(columns="Spectrum")
        frame.to_csv(psm, sep="\t", index=False)
        paths[arm] = {"run_a": psm}
    _bind_searches(monkeypatch, paths)

    pooled, per_run = figures._search_assignment_comparison(tmp_path, {"run_a"}, _ANALYSIS_IDENTITY)

    assert pooled.an_minus.spectra.total == 1
    assert pooled.an_plus.spectra.total == 2
    assert per_run["spectrum_identifier"].eq("unavailable").all()
    assert per_run["spectrum_counting_unit"].eq("accepted rows").all()


def test_search_assignment_comparison_rejects_appended_assignment_in_an_minus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    standard = _write_perrun_psm(tmp_path / "standard" / "psm.tsv", "run_a", ["NOVELPEPK"], [])
    augmented = _write_perrun_psm(tmp_path / "augmented" / "psm.tsv", "run_a", ["NOVELPEPK"], [])
    _bind_searches(
        monkeypatch,
        {
            figures.UHGP90_STANDARD_SEARCH_ARM: {"run_a": standard},
            figures.UHGP90_SEARCH_ARM: {"run_a": augmented},
        },
    )

    with pytest.raises(ValueError, match="AN- contains an appended AlphaNovo assignment"):
        figures._search_assignment_comparison(tmp_path, {"run_a"}, _ANALYSIS_IDENTITY)


@pytest.mark.parametrize("bad_arm", [figures.UHGP90_STANDARD_SEARCH_ARM, figures.UHGP90_SEARCH_ARM])
def test_search_assignment_comparison_validates_each_complete_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_arm: str,
) -> None:
    paths_by_arm = {}
    for arm in (figures.UHGP90_STANDARD_SEARCH_ARM, figures.UHGP90_SEARCH_ARM):
        psm = _write_perrun_psm(tmp_path / arm / "psm.tsv", "run_a", [], ["HOSTPEPK"])
        paths_by_arm[arm] = {"run_a": psm}
    paths_by_arm[bad_arm] = {}
    _bind_searches(monkeypatch, paths_by_arm)

    with pytest.raises(ValueError, match=bad_arm):
        figures._search_assignment_comparison(tmp_path, {"run_a"}, _ANALYSIS_IDENTITY)


def test_pooled_assignment_table_round_trips_through_its_reader(tmp_path: Path) -> None:
    path = tmp_path / "assignments.csv"
    figures._pooled_assignment_table(_ASSIGNMENTS, "uhgp90_standard", "uhgp90").to_csv(path, index=False)

    assert figures._read_search_assignments(path) == _ASSIGNMENTS


def test_pooled_support_retains_peptide_rows_across_runs(tmp_path: Path) -> None:
    _write_pooled_search(
        tmp_path,
        ["RUN_A", "RUN_B"],
        appended=["PEPTIDEAK", "SHAREDPEPK"],
        basis=["CONTAMPEPK"],
    )
    predictions = pd.DataFrame(
        {
            "sample": ["RUN_A", "RUN_A", "RUN_A", "RUN_B", "RUN_B", "RUN_B"],
            "norm": ["PEPTIDEAK", "PEPTIDEAK", "CATAGPEPK", "SHAREDPEPK", "PEPTIDEAK", "CATAGPEPK"],
        }
    )

    kept = figures._restrict_to_pooled_search_supported(predictions, tmp_path)

    assert list(kept.index) == [0, 1, 3, 4]


def test_pooled_support_requires_complete_analysed_cohort(tmp_path: Path) -> None:
    _write_pooled_search(tmp_path, ["RUN_A"], appended=["PEPTIDEAK"], basis=[])
    predictions = pd.DataFrame({"sample": ["RUN_A", "RUN_B"], "norm": ["PEPTIDEAK", "OTHERPEPK"]})

    with pytest.raises(ValueError, match="RUN_B"):
        figures._restrict_to_pooled_search_supported(predictions, tmp_path)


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


def test_mass_only_microbial_peptide_stays_in_taxonomy_denominator_as_unresolved(tmp_path: Path) -> None:
    exact_hits = tmp_path / "microbial_hits.tsv"
    pd.DataFrame({"peptide": ["EXACTPEPK"], "protein_id": ["G1_001"]}).to_csv(
        exact_hits,
        sep="\t",
        index=False,
    )
    lineages = pd.DataFrame(
        {
            "Genome": ["G1"],
            "domain": ["Bacteria"],
            "phylum": ["Bacillota"],
            "class": ["Clostridia"],
            "order": ["Lachnospirales"],
            "family": ["Lachnospiraceae"],
            "genus": ["Blautia"],
            "species": ["Blautia_A"],
        }
    )

    lca = figures._peptide_lca(
        exact_hits,
        None,
        lineages,
        peptide_universe={"EXACTPEPK", "MASSONLYK"},
    ).set_index("norm")

    assert set(lca.index) == {"EXACTPEPK", "MASSONLYK"}
    assert lca.loc["MASSONLYK", figures.RANKS].isna().all()
    specificity = figures._taxonomy_specificity_summary(lca.reset_index()).set_index("deepest_lca_rank")
    assert specificity.loc["unresolved", "n_peptides"] == 1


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
    assert set(similarity["metric"]) == {"Pooled-search-supported peptides"}
    assert set(zip(similarity["sample_a"], similarity["sample_b"], strict=True)) == {
        ("TechnicalReplicates_1", "TechnicalReplicates_2"),
        ("TechnicalReplicates_1", "TechnicalReplicates_3"),
        ("TechnicalReplicates_2", "TechnicalReplicates_3"),
    }
    all_peptides = similarity[
        (similarity["metric"] == "Pooled-search-supported peptides")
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


def _synthetic_overview_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames shaped like the real inputs, with the longest GTDB names the tree has to fit."""
    similarity = pd.DataFrame(
        [
            {"group": group, "metric": "Pooled-search-supported peptides", "jaccard": value}
            for value in (0.5, 0.4)
            for _, group in figures.SIMILARITY_GROUPS
        ]
    )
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
    return similarity, specificity, micro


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
    for ax in fig.findobj(mpl.axes.Axes):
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
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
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


def test_composite_stamps_panel_letters_in_reading_order_without_embedded_legends() -> None:
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
        specificity,
        micro,
        _FUNNEL,
    )

    letters = [text for text in fig.texts if (text.get_gid() or "").startswith("panel-letter:")]
    assert [text.get_text() for text in letters] == list("abcdef")
    assert [text.get_gid() for text in letters] == [f"panel-letter:{letter}" for letter in "abcdef"]
    assert all(text.get_fontsize() == plot_settings.panel_label["size"] for text in letters)
    assert all(text.get_fontweight() == plot_settings.panel_label["weight"] for text in letters)
    assert fig.legends == []
    plt.close(fig)


def test_replicate_panel_is_descriptive_without_p_values_or_stars() -> None:
    similarity, _, _ = _synthetic_overview_frames()
    fig, ax = plt.subplots()
    figures._draw_source_similarity(ax, similarity)

    annotations = {text.get_text() for text in ax.texts}
    assert annotations.isdisjoint({"*", "**", "***", "ns"})
    assert not any("p =" in text.lower() or "vs tech" in text.lower() for text in annotations)
    plt.close(fig)


def test_assignment_panel_gives_each_measure_its_own_axis() -> None:
    fig, ax = plt.subplots()
    figures._draw_search_assignments(ax, _ASSIGNMENTS)

    axes = [ax, *ax.child_axes]
    assert len(axes) == 2
    captions = [text.get_text() for axis in axes for text in axis.texts if text.get_text() in {"Spectra", "Sequences"}]
    assert captions == ["Spectra", "Sequences"]
    for axis in axes:
        assert [tick.get_text() for tick in axis.get_xticklabels()] == [figures.ASSIGNMENT_PAIR_LABEL]
        assert [tick.get_text() for tick in axis.get_xticklabels(minor=True)] == list(figures.ASSIGNMENT_TICK_LABELS)
        assert len({round(patch.get_x() + patch.get_width() / 2, 6) for patch in axis.patches}) == 2
        assert axis.get_legend() is None
    # Separate scales: the sequences axis tops out far below the spectra axis.
    assert axes[1].get_ylim()[1] < axes[0].get_ylim()[1]
    assert axes[0].get_position().x1 < axes[1].get_position().x0
    plt.close(fig)


def test_assignment_key_sits_under_panel_b_title_inside_the_row_b_band() -> None:
    """Panel b's fill key is drawn in the band above the row-b axes, not on a separate page."""
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro, _FUNNEL)
    provenance = figures._provenance_summary(_FUNNEL)
    slots = figures._overview_slots(specificity, provenance)
    boxes = figures._overview_column_boxes(slots, specificity, provenance)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [text for text in fig.texts if (text.get_gid() or "").startswith("assignment-key-label:")]
    swatches = [patch for patch in fig.patches if (patch.get_gid() or "").startswith("assignment-key-swatch:")]

    assert [text.get_text() for text in labels] == list(figures.ASSIGNMENT_KEY_LABELS)
    assert [patch.get_facecolor() for patch in swatches] == [
        mpl.colors.to_rgba(figures.ASSIGNMENT_BASIS_FILL),
        mpl.colors.to_rgba(figures.ASSIGNMENT_ALPHANOVO_FILL),
    ]
    axes_top = boxes["assignment"][1] + boxes["assignment"][3]
    row_top = sum(slots["similarity"]) - figures.OVERVIEW_TITLE_MM / figures.OVERVIEW_HEIGHT_MM
    inverse = fig.transFigure.inverted()
    for artist in [*labels, *swatches]:
        box = artist.get_window_extent(renderer).transformed(inverse)
        assert box.y0 >= axes_top
        assert box.y1 <= row_top
    assert figures.OVERVIEW_TITLES["tree"] == "GTDB taxonomic containment"
    assert not any(name.startswith("fig5_legend") for name in figures.FIGURE_OUTPUT_NAMES)
    plt.close(fig)


def test_taxonomy_validates_root_provenance_before_reading_figure_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_attempted = False

    def refuse(_root: Path) -> dict:
        raise ValueError("stale root provenance")

    def read_parquet(_path: Path) -> pd.DataFrame:
        nonlocal read_attempted
        read_attempted = True
        raise AssertionError("figure input was read before provenance validation")

    monkeypatch.setattr(figures, "validate_frozen_root_provenance", refuse)
    monkeypatch.setattr(figures.pd, "read_parquet", read_parquet)

    with pytest.raises(ValueError, match="stale root provenance"):
        figures.taxonomy(tmp_path)
    assert not read_attempted


def _figure_provenance_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    summary = tmp_path / "summary"
    summary.mkdir()
    root_output = summary / "analysis_runs.csv"
    root_output.write_text("sample,total\nrun_a,1\n")
    (tmp_path / "PROVENANCE.json").write_text("{}\n")
    lineage = tmp_path / "reference" / "genomes-all_metadata.tsv"
    lineage.parent.mkdir()
    lineage.write_text("genome\tlineage\n")
    pooled_artifacts = _write_pooled_search(tmp_path, ["run_a"], appended=["PEPTIDEK"], basis=[])
    for name in figures.FIGURE_OUTPUT_NAMES:
        (summary / name).write_text(f"{name}\n")

    completions = {}
    artifacts = {}
    complete_files = {}
    for arm in figures.FIGURE_SEARCH_ARMS:
        run_dir = tmp_path / "verification" / "perrun" / arm / "run_a"
        run_dir.mkdir(parents=True)
        psm = run_dir / "psm.tsv"
        search_fasta = run_dir / "search.fasta"
        psm.write_text("Peptide\tProtein\nPEPTIDEK\tsp|P1|\n")
        search_fasta.write_text(">sp|P1|\nPEPTIDEK\n")
        complete = run_dir / "COMPLETE.json"
        complete.write_text('{"sentinel": "unchanged"}\n')
        completion = {
            "schema": "dda_per_run_completion/v1",
            "run": "run_a",
            "arm": arm,
            "source_identity": {"analysis": _ANALYSIS_IDENTITY},
            "input_identity": {"generated": {"search_fasta": figures._file_identity(search_fasta)}},
            "outputs": {"psm": figures._file_identity(psm)},
            "validated_counts": {"psms": 1},
        }
        completions[arm] = completion
        artifacts[(arm, "psm")] = psm
        artifacts[(arm, "search_fasta")] = search_fasta
        complete_files[arm] = complete

    search_identities = []

    def reader(
        _root: Path,
        arm: str,
        *,
        require_current_producer: bool,
        analysis_identity: dict,
    ) -> dict[str, SimpleNamespace]:
        assert not require_current_producer
        search_identities.append(analysis_identity)
        return {"run_a": SimpleNamespace(completion=completions[arm])}

    identity_calls = []

    def analysis_identity(_root: Path, *, require_current_producer: bool = True) -> dict:
        assert not require_current_producer
        identity_calls.append(_root)
        return _ANALYSIS_IDENTITY

    pooled_identity_calls = []
    pooled_identity = figures._pooled_prediction_search_inputs

    def pooled_inputs(output_root: Path, analysed: set[str]) -> dict[str, dict]:
        pooled_identity_calls.append((output_root, analysed))
        return pooled_identity(output_root, analysed)

    monkeypatch.setattr(figures, "validated_run_searches", reader)
    monkeypatch.setattr(figures, "validated_analysis_identity", analysis_identity)
    monkeypatch.setattr(figures, "_pooled_prediction_search_inputs", pooled_inputs)
    return SimpleNamespace(
        summary=summary,
        root_output=root_output,
        root_provenance={
            "selected_operating_point": {"layer": "both", "min_anchor": 8},
            "summary_outputs": {"analysis_runs": figures._file_identity(root_output)},
        },
        completions=completions,
        artifacts=artifacts,
        complete_files=complete_files,
        pooled_artifacts=pooled_artifacts,
        search_identities=search_identities,
        identity_calls=identity_calls,
        pooled_identity_calls=pooled_identity_calls,
    )


def test_figure_provenance_binds_outputs_and_prunes_unbound_summary_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _figure_provenance_fixture(tmp_path, monkeypatch)
    summary = fixture.summary
    root_provenance = fixture.root_provenance
    figures._publish_figures_provenance(
        tmp_path,
        root_provenance,
        {"run_a"},
        _ANALYSIS_IDENTITY,
        prune_unprovenanced=False,
    )
    assert len(fixture.search_identities) == 3
    assert len(fixture.pooled_identity_calls) == 1
    assert all(identity is _ANALYSIS_IDENTITY for identity in fixture.search_identities)
    assert fixture.identity_calls == []
    manifest = figures.validate_figures_provenance(tmp_path, analysis_identity=_ANALYSIS_IDENTITY)
    assert len(fixture.pooled_identity_calls) == 2
    orphan = summary / "orphan.png"
    orphan.write_text("stale\n")
    removed = figures._prune_unprovenanced_summary(tmp_path, root_provenance, manifest)

    assert removed == [orphan]
    assert not orphan.exists()
    assert fixture.root_output.is_file()
    assert (summary / figures.FIGURES_PROVENANCE_NAME).is_file()
    assert set(manifest["outputs"]) == set(figures.FIGURE_OUTPUT_NAMES)
    assert manifest["dda_searches"] == {arm: {"run_a": fixture.completions[arm]} for arm in figures.FIGURE_SEARCH_ARMS}
    assert manifest["pooled_prediction_search"] == {
        name: figures._file_identity(path) for name, path in fixture.pooled_artifacts.items()
    }
    assert figures.validate_figures_provenance(tmp_path) == manifest
    assert len(fixture.pooled_identity_calls) == 3
    assert fixture.identity_calls == [tmp_path]
    assert len(fixture.search_identities) == 3 * len(figures.FIGURE_SEARCH_ARMS)
    assert all(identity is _ANALYSIS_IDENTITY for identity in fixture.search_identities)


@pytest.mark.parametrize("artifact_name", ["psm", "search_fasta"])
def test_figure_provenance_rejects_nested_dda_artifact_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_name: str,
) -> None:
    fixture = _figure_provenance_fixture(tmp_path, monkeypatch)
    figures._write_figures_provenance(
        tmp_path,
        fixture.root_provenance,
        {"run_a"},
        _ANALYSIS_IDENTITY,
    )
    complete = fixture.complete_files[figures.PREDS_SEARCH_ARM]
    complete_before = complete.read_bytes()
    artifact = fixture.artifacts[(figures.PREDS_SEARCH_ARM, artifact_name)]
    artifact.write_text(artifact.read_text() + "mutation\n")

    with pytest.raises(ValueError):
        figures.validate_figures_provenance(tmp_path)
    assert complete.read_bytes() == complete_before


@pytest.mark.parametrize(
    "artifact_name",
    ["target_fasta", "manifest", "workflow", "psm", "filter_log", "search_database"],
)
def test_figure_provenance_rejects_pooled_search_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_name: str,
) -> None:
    fixture = _figure_provenance_fixture(tmp_path, monkeypatch)
    figures._write_figures_provenance(
        tmp_path,
        fixture.root_provenance,
        {"run_a"},
        _ANALYSIS_IDENTITY,
    )
    artifact = fixture.pooled_artifacts[artifact_name]
    artifact.write_text(artifact.read_text() + "mutation\n")

    with pytest.raises((FileNotFoundError, ValueError)):
        figures.validate_figures_provenance(tmp_path)


def test_both_columns_span_the_canvas_with_no_dead_strip() -> None:
    """Every millimetre of canvas height belongs to a column, and the columns are equal.

    The left column is three tiled panels. The right is the disc between its title band and the
    key strip. Both run the full height, so they start and end on the same lines. This is the
    whole reason the column is solved rather than placed: three hand-tuned boxes leave a dead
    strip under the donut, which is what the composite used to show.
    """
    _, specificity, _ = _synthetic_overview_frames()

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
    title = figures.OVERVIEW_TREE_TITLE_MM / figures.OVERVIEW_HEIGHT_MM
    assert tree_bottom == pytest.approx(strip, abs=1e-12)
    assert tree_bottom + tree_height + title == pytest.approx(1.0, abs=1e-12)


def test_every_panel_draws_inside_its_own_slot() -> None:
    """The slots have no gap between them, so an overrun lands on a neighbour's content."""
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
        specificity,
        micro,
        _FUNNEL,
    )

    renderer = fig.canvas.get_renderer()
    slots = figures._overview_slots(specificity, figures._provenance_summary(_FUNNEL))
    # The builder adds the left column first, in slot order with row b's pair side by side;
    # the donut's equal-aspect box is shrunk from the rectangle it was given, so it cannot be
    # found by matching that rectangle.
    panel_slots = {**slots, "assignment": slots["similarity"]}
    panels = ("schematic", "assignment", "similarity", "specificity")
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
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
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
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
        specificity,
        micro,
        _FUNNEL,
    )

    assert _colliding_labels(fig) == []
    plt.close(fig)


def test_depth_ramp_and_clade_palette_share_no_colour() -> None:
    """No exact colour may carry both a taxonomic depth and a phylum identity.

    Both schemes now share a cool visual theme, but depth remains an ordered sequential ramp
    and phyla remain unordered qualitative categories. Grey is excluded because it marks the
    category with no name.
    """
    summary = pd.DataFrame({"deepest_lca_rank": [*figures.TAXONOMY_SPECIFICITY_RANKS, "unresolved"]})
    depth = set(figures._specificity_colors(summary))
    clades = set(figures.TREE_PHYLUM_COLORS)
    neutral = {to_hex(plot_settings.na_color), figures.TREE_POOLED_FILL}

    assert len(depth) == len(figures.TAXONOMY_SPECIFICITY_RANKS) + 1
    assert (depth - neutral) & clades == set()
    assert clades & neutral == set()


def test_tree_separates_genera_with_shades_of_their_phylum_color() -> None:
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 4,
            "genus": ["Roseburia", "Blautia_A", "Agathobacter", "Coprococcus_A"],
            "species": [
                "Roseburia intestinalis",
                "Blautia_A wexlerae",
                "Agathobacter rectalis",
                "Coprococcus_A comes",
            ],
        }
    )
    root = figures._build_taxonomy_tree(micro)
    colors = figures._tree_node_colors(root)
    phylum = root.children[0]
    genera = [node for node in phylum.children if not node.pooled]
    base = figures._tree_phylum_colors(root)[phylum.name]
    base_hue = mpl.colors.rgb_to_hsv(to_rgb(base))[0]

    assert colors[phylum.key] == base
    assert len({colors[genus.key] for genus in genera}) == len(genera)
    for genus in genera:
        assert mpl.colors.rgb_to_hsv(to_rgb(colors[genus.key]))[0] == pytest.approx(base_hue, abs=0.005)
        assert all(colors[species.key] == colors[genus.key] for species in genus.children)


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
    _, _, micro = _synthetic_overview_frames()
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


def test_taxonomy_intervals_exactly_partition_each_parent() -> None:
    """Every displayed parent is the angular union of its descendant equal leaf slots."""
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)
    figures._place_tree(root, figures._tree_geometry(1.0))

    for parent in figures._walk_tree(root):
        if not parent.children:
            continue
        children = sorted(parent.children, key=lambda child: child.theta_min)
        assert parent.theta_min == pytest.approx(children[0].theta_min)
        assert parent.theta_max == pytest.approx(children[-1].theta_max)
        child_width = sum(child.theta_max - child.theta_min for child in children)
        assert child_width == pytest.approx(parent.theta_max - parent.theta_min)
        for child in children:
            assert child.theta_min >= parent.theta_min
            assert child.theta_max <= parent.theta_max
        for left, right in itertools.pairwise(children):
            assert left.theta_max == pytest.approx(right.theta_min)


def test_taxonomy_sectors_use_their_node_intervals_and_nested_rank_bands() -> None:
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)
    geometry = figures._tree_geometry(1.0)
    figures._place_tree(root, geometry)
    colors = figures._tree_node_colors(root)

    def color_of(node: figures.TaxonNode) -> str:
        return figures.TREE_POOLED_FILL if node.pooled else colors[node.key]

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    sectors = figures._draw_taxonomy_sectors(ax, root, geometry, color_of)

    nodes = {node.key: node for node in figures._walk_tree(root) if node.rank != "root"}
    assert set(sectors) == set(nodes)
    for key, patch in sectors.items():
        node = nodes[key]
        inner, outer = figures._tree_sector_radial_bounds(node, geometry)
        assert patch.get_x() == pytest.approx(node.theta_min)
        assert patch.get_width() == pytest.approx(node.theta_max - node.theta_min)
        assert patch.get_y() == pytest.approx(inner)
        assert patch.get_height() == pytest.approx(outer - inner)
        assert patch.get_alpha() == pytest.approx(figures.TREE_SECTOR_ALPHA[node.rank])
        assert to_hex(patch.get_edgecolor()) == to_hex(figures.BaseColors.get("white"))
        assert patch.get_linewidth() == pytest.approx(plot_settings.linewidths["small"])
        if node.pooled:
            assert to_hex(patch.get_facecolor()) == figures.TREE_POOLED_FILL
    assert any(node.pooled for node in nodes.values())
    plt.close(fig)


def test_taxonomy_panel_has_no_node_link_branch_artists() -> None:
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)
    leaves = figures._tree_leaves(root)
    fig = plt.figure(figsize=figures.publication_figure_size(figures.DOUBLE_COLUMN_MM, figures.OVERVIEW_HEIGHT_MM))
    ax = fig.add_axes(figures.OVERVIEW_TREE_BOX, projection="polar")

    figures._draw_taxonomy_tree(
        ax,
        root,
        {"phylum": 70.0, "genus": 40.0, "species": 30.0},
        len(micro),
    )

    assert not ax.collections
    sectors = [patch for patch in ax.patches if (patch.get_gid() or "").startswith("taxonomy-sector:")]
    assert len(sectors) == len(list(figures._walk_tree(root))) - 1
    bar_guides = [line for line in ax.lines if len(line.get_xdata()) == 2]
    assert len(bar_guides) == len(leaves)
    assert not [line for line in ax.lines if len(line.get_xdata()) == 1]
    for line, leaf in zip(bar_guides, leaves, strict=True):
        assert line.get_xdata() == pytest.approx([leaf.theta, leaf.theta])
        assert line.get_ydata()[0] == pytest.approx(leaf.radius)
    plt.close(fig)


def test_tree_geometry_scales_every_radius_together() -> None:
    """The measured label scale has to move the rings, the bar track and the labels as one."""
    scaled = figures._tree_geometry(0.5)

    assert scaled.label_radius == pytest.approx(figures.TREE_LABEL_RADIUS * 0.5)
    assert scaled.bar_base == pytest.approx(figures.TREE_BAR_BASE * 0.5)
    assert scaled.bar_span == pytest.approx(figures.TREE_BAR_SPAN * 0.5)
    assert scaled.rings["species"] == pytest.approx(figures.TREE_RING_RADII["species"] * 0.5)


def test_source_funnel_folds_tiers_into_ring_groups() -> None:
    pm = pd.DataFrame(
        {
            "tier": [
                "microbial",
                "microbial",
                "shared",
                "human",
                "uhgp100",
                "uniref100_several",
                "gpd",
                "diet",
                "uniref100_eukaryota",
                "unmatched",
            ],
            "microbial": [True, True, True, False, False, False, False, False, False, False],
        }
    )

    funnel = figures._source_funnel(pm)

    assert funnel == {
        "rows": 10,
        "tree": 3,
        "microbial": 5,
        "phage": 1,
        "human": 1,
        "diet": 1,
        "fungi": 0,
        "eukaryota": 1,
        "contaminant": 0,
        "unmatched": 1,
    }
    assert sum(funnel[key] for key, _ in figures.SOURCE_BREAKDOWN) == funnel["rows"]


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


def test_species_heatmap_separators_use_shared_stroke_settings() -> None:
    matrix, _, _, _ = figures._species_by_sample_matrix(_synthetic_species_rows())
    columns = figures._species_by_sample_columns(matrix)
    order = [sample for _, samples in columns for sample in samples]
    fig, ax = plt.subplots()

    figures._draw_species_heatmap(ax, matrix, order, columns, plot_settings.font_sizes["small"])

    assert ax.lines
    assert {line.get_linewidth() for line in ax.lines} == {plot_settings.linewidths["large"]}
    plt.close(fig)


def test_species_panel_draws_no_two_labels_on_top_of_each_other() -> None:
    """25 rows of binomials beside a phylum track and a colour bar is a tight left margin."""
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)

    fig, table = figures._species_by_sample_figure(_synthetic_species_rows(), root)

    assert _colliding_labels(fig) == []
    assert len(table) == figures.SPECIES_BY_SAMPLE_CAP + 1
    plt.close(fig)


def test_species_data_panels_have_no_embedded_legends() -> None:
    _, _, overview_micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(overview_micro)
    rows = _synthetic_species_rows()
    heatmap, _ = figures._species_by_sample_figure(rows, root)
    dots = figures._species_dotplot_figure(rows, root)

    for fig in (heatmap, dots):
        assert fig.legends == []
        assert all(ax.get_legend() is None for ax in fig.axes)
        plt.close(fig)


def test_species_standalone_legend_binds_depth_fills_and_dot_sizes(tmp_path: Path) -> None:
    rows = _synthetic_species_rows()
    legend = figures._species_by_sample_legend_figure(rows)
    labels = {text.get_text() for item in legend.legends for text in item.get_texts()}
    titles = {item.get_title().get_text() for item in legend.legends}

    assert f"{figures.SPECIES_BY_SAMPLE_CAP} drawn species" in labels
    assert "Sparse tail (4 more species)" in labels
    assert {"1", "10"} <= labels
    assert titles == {"Per-run species-resolved depth", "Dot area: distinct peptides in that run"}
    plt.close(legend)

    figures._species_by_sample_legend(rows, tmp_path / "species_by_sample_legend")
    for suffix in (".pdf", ".svg", ".png"):
        assert (tmp_path / f"species_by_sample_legend{suffix}").is_file()
        assert f"species_by_sample_legend{suffix}" in figures.FIGURE_OUTPUT_NAMES
    left, top, right, bottom = _ink_extent(tmp_path / "species_by_sample_legend.png")
    assert right - left >= SLOT_FILL_FLOOR
    assert bottom - top >= SLOT_FILL_FLOOR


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
    """Row c's panels align while their cool encodings retain distinct exact colours.

    Panel d is a directly annotated source partition and panel e is an ordered resolution
    funnel. Their fills share the warm/cool theme but answer different questions, so an exact
    colour still cannot be reused across provenance, depth, or clade identity.
    """
    _, specificity, _ = _synthetic_overview_frames()
    provenance = figures._provenance_summary(_FUNNEL)
    slots = figures._overview_slots(specificity, provenance)
    row_c = figures._row_c_boxes(specificity, provenance)

    assert row_c["provenance"][0] + row_c["provenance"][1] < row_c["specificity"][0]

    funnel_box = figures._overview_column_boxes(slots, specificity, provenance)["specificity"]
    centre = figures._ring_centre(slots)
    assert funnel_box[1] + funnel_box[3] / 2 == pytest.approx(centre, abs=1e-12)

    provenance_fills = set(figures.SOURCE_RING_COLORS.values())
    depth = set(figures._specificity_colors(specificity))
    clades = set(figures.TREE_PHYLUM_COLORS)
    assert provenance_fills & depth == set()
    assert provenance_fills & clades == set()
    assert depth & clades == set()


def test_provenance_rotation_centres_the_minor_slices_on_nine_oclock() -> None:
    provenance = figures._provenance_summary(_FUNNEL)
    counts = provenance["n_peptides"].to_numpy(dtype=float)
    start = figures._provenance_start_angle(provenance)
    minor_sweep = 360.0 * counts[1:].sum() / counts.sum()
    minor_start = start - 360.0 * counts[0] / counts.sum()

    assert (minor_start - 0.5 * minor_sweep) % 360.0 == pytest.approx(180.0)
    minors, major, centre_x = figures._provenance_layout(provenance, plot_settings.font_sizes["small"])
    assert [entry["row"].deepest_lca_rank for entry in minors] == provenance["deepest_lca_rank"].tolist()[1:][::-1]
    assert all(entry["x"] < 0.0 for entry in minors)
    assert major["label_x"] == centre_x
    assert major["label_y"] < -0.5 * figures.OVERVIEW_PROVENANCE_DONUT_MM


def test_provenance_panel_uses_direct_annotations_and_tree_keeps_both_keys() -> None:  # noqa: PLR0915
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(
        _SCHEMATIC_RUNS,
        _ASSIGNMENTS,
        similarity,
        specificity,
        micro,
        _FUNNEL,
    )
    provenance = figures._provenance_summary(_FUNNEL)
    root = figures._build_taxonomy_tree(micro)
    panels = [ax for ax in fig.axes if ax.get_gid() == "provenance-panel"]
    phylum_keys = [ax for ax in fig.axes if ax.get_gid() == "tree-phylum-key"]
    bar_keys = [ax for ax in fig.axes if ax.get_gid() == "tree-bar-key"]

    assert len(panels) == 1
    panel = panels[0]
    assert len(panel.lines) == len(provenance)
    assert {line.get_gid() for line in panel.lines} == {
        f"provenance-leader:{key}" for key in provenance["deepest_lca_rank"]
    }
    labels = {
        text.get_gid().removeprefix("provenance-label:"): text.get_text()
        for text in panel.texts
        if (text.get_gid() or "").startswith("provenance-label:")
    }
    assert labels == dict(zip(provenance["deepest_lca_rank"], figures._provenance_labels(provenance), strict=True))
    assert labels["microbial"].count("\n") == 1
    assert all("\n" not in label for key, label in labels.items() if key != "microbial")
    ordered_labels = sorted(
        (text for text in panel.texts if (text.get_gid() or "").startswith("provenance-label:")),
        key=lambda text: -text.get_position()[1],
    )
    by_count = sorted((key for key, _ in figures.SOURCE_BREAKDOWN), key=lambda key: -_FUNNEL[key])
    assert [text.get_gid().removeprefix("provenance-label:") for text in ordered_labels] == [*by_count[1:], by_count[0]]
    assert ordered_labels[0].get_gid() == "provenance-label:unmatched"
    assert ordered_labels[-1].get_gid() == "provenance-label:microbial"
    assert all(isinstance(patch, mpl.patches.Wedge) for patch in panel.patches)
    minor_leaders = [line for line in panel.lines if line.get_gid() != "provenance-leader:microbial"]
    _, _, centre_x = figures._provenance_layout(provenance, figures.plot_settings.font_sizes["small"])
    donut_left = centre_x - 0.5 * figures.OVERVIEW_PROVENANCE_DONUT_MM
    assert all(line.get_xdata()[-1] < donut_left for line in minor_leaders)
    major_leader = next(line for line in panel.lines if line.get_gid() == "provenance-leader:microbial")
    assert major_leader.get_xdata()[0] == major_leader.get_xdata()[-1]
    starts = [line.get_ydata()[0] for line in panel.lines]
    ends = [line.get_ydata()[-1] for line in panel.lines]
    assert np.argsort(starts).tolist() == np.argsort(ends).tolist()

    row_c = figures._row_c_boxes(specificity, provenance)["provenance"]
    panel_box = panel.get_position()
    assert panel_box.width == pytest.approx(row_c[1])
    panel_height_mm = panel_box.height * figures.OVERVIEW_HEIGHT_MM
    specificity_box = figures._overview_column_boxes(
        figures._overview_slots(specificity, provenance), specificity, provenance
    )["specificity"]
    assert panel_height_mm <= figures._ring_band_mm(specificity, provenance) + 1e-9
    assert specificity_box[3] * figures.OVERVIEW_HEIGHT_MM <= figures._ring_band_mm(specificity, provenance) + 1e-9
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_pixels = panel.get_window_extent(renderer)
    for text in (text for text in panel.texts if text.get_gid()):
        text_box = text.get_window_extent(renderer)
        assert text_box.x0 >= panel_pixels.x0
        assert text_box.x1 <= panel_pixels.x1
        assert text_box.y0 >= panel_pixels.y0
        assert text_box.y1 <= panel_pixels.y1

    assert len(bar_keys) == 1
    assert figures.TREE_KEY_TITLE in {text.get_text() for text in bar_keys[0].texts}
    assert len(phylum_keys) == 1
    expected_phyla = [handle.get_label() for handle in figures._tree_phylum_handles(root)]
    phylum_labels = [
        text.get_text() for text in phylum_keys[0].texts if (text.get_gid() or "").startswith("tree-phylum-key-label:")
    ]
    assert phylum_labels == expected_phyla
    assert [to_hex(patch.get_facecolor()) for patch in phylum_keys[0].patches] == [
        to_hex(handle.get_facecolor()) for handle in figures._tree_phylum_handles(root)
    ]
    phylum_box = phylum_keys[0].get_position()
    assert tuple(phylum_box.bounds) == pytest.approx(figures.OVERVIEW_PHYLUM_KEY_BOX)
    assert phylum_box.y1 <= figures.OVERVIEW_STRIP_FRACTION
    assert not fig.legends
    plt.close(fig)


def test_resolution_funnel_nests_and_is_drawn_that_way() -> None:
    """Each funnel tier is the cumulative subset resolved to that rank or deeper."""
    _, specificity, _ = _synthetic_overview_frames()
    specificity = specificity.copy()
    specificity["n_peptides"] *= 1_000
    funnel = figures._resolution_funnel(specificity)

    assert list(funnel["deepest_lca_rank"]) == list(reversed(figures.TAXONOMY_SPECIFICITY_RANKS))
    resolved = list(funnel["resolved"])
    assert resolved == sorted(resolved, reverse=True), "a deeper rank cannot hold more peptides"
    assert list(funnel["share"]) == sorted(funnel["share"], reverse=True)
    for shallow, deep in itertools.pairwise(funnel.itertuples(index=False)):
        assert shallow.resolved - deep.resolved == shallow.stops
    total = int(specificity["n_peptides"].sum())
    unresolved = int(specificity.loc[specificity["deepest_lca_rank"] == "unresolved", "n_peptides"].iloc[0])
    assert total - int(funnel["resolved"].iloc[0]) == unresolved

    fig, ax = plt.subplots()
    figures._draw_resolution_funnel(ax, specificity, plot_settings.font_sizes["small"])
    bars = [patch for patch in ax.patches if isinstance(patch, mpl.patches.Rectangle)]
    connectors = [patch for patch in ax.patches if isinstance(patch, mpl.patches.Polygon)]
    assert len(bars) == len(funnel)
    assert len(connectors) == len(funnel) - 1
    widths = [bar.get_width() for bar in bars]
    label_x, centre_x, max_width, value_x = figures._funnel_columns(funnel, plot_settings.font_sizes["small"])
    assert widths == pytest.approx(max_width * funnel["share"].to_numpy() / 100.0)
    assert centre_x + 0.5 * max_width < value_x
    assert label_x < centre_x - 0.5 * max_width
    assert all(bar.get_height() == pytest.approx(figures.FUNNEL_BAR_H) for bar in bars)
    for connector, top_width, bottom_width in zip(connectors, widths[:-1], widths[1:], strict=True):
        vertices = connector.get_xy()
        assert vertices[1, 0] - vertices[0, 0] == pytest.approx(top_width)
        assert vertices[2, 0] - vertices[3, 0] == pytest.approx(bottom_width)
    rank_labels = ax.texts[:-1:2]
    value_labels = ax.texts[1:-1:2]
    assert [text.get_text() for text in value_labels] == [
        f"{entry.share:.0f}% ({entry.resolved:,})" for entry in funnel.itertuples(index=False)
    ]
    assert all(text.get_ha() == "left" for text in [*rank_labels, ax.texts[-1]])
    assert all(text.get_ha() == "right" for text in value_labels)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    for bar, text in zip(bars, value_labels, strict=True):
        bar_right = ax.transData.transform((bar.get_x() + bar.get_width(), 0.0))[0]
        text_box = text.get_window_extent(renderer)
        assert text_box.x0 >= bar_right
        assert text_box.x1 <= axes_box.x1
    plt.close(fig)


def test_schematic_height_is_set_not_left_over() -> None:
    """The schematic is a diagram: its type does not grow with the space it is given.

    It used to be the column's sink, so every millimetre the violin and donut did not need
    became dead height. Row c absorbs the remainder because the funnel tiers use their
    allotted height. Feeding row c two different frames must still leave the schematic slot
    unchanged.
    """
    _, specificity, _ = _synthetic_overview_frames()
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
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, *_synthetic_overview_frames(), _FUNNEL)
    fig.canvas.draw()
    tree = next(ax for ax in fig.axes if ax.name == "polar")
    centre = np.asarray(tree.transData.transform((0.0, 0.0)))
    hub_circle = next(line for line in tree.lines if len(line.get_xydata()) == 361)
    radius = np.hypot(*(tree.transData.transform(hub_circle.get_xydata()) - centre).T).mean()
    text = next(t for t in tree.texts if "microbial rows" in t.get_text())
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

    ramp = figures.BaseColormaps.get(figures.TAXONOMY_SPECIFICITY_CMAP)
    elsewhere = list(figures.TREE_PHYLUM_COLORS)
    elsewhere += [to_hex(ramp(v)) for v in np.linspace(*figures.TAXONOMY_SPECIFICITY_CLIP, len(figures.TREE_RANKS))]
    elsewhere += [figures.TREE_POOLED_FILL, figures.TREE_INK, "#ffffff"]
    other = _cielab(elsewhere)
    for key, coordinates in zip(ring, lab, strict=True):
        distances = np.linalg.norm(other - coordinates, axis=1)
        nearest = int(distances.argmin())
        assert distances[nearest] >= 20.0, (
            f"{key} is {distances[nearest]:.1f} CIELAB units from {elsewhere[nearest]} in another panel"
        )
