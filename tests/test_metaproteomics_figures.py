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

from alphanovo.utils.figures.defaults import plot_settings
from experiments.metaproteomics_explorations import figure_sources, figures, package_mapping_figures

# Run counts for the design schematic; the panel keys them by the arm labels the violin uses.
_SCHEMATIC_RUNS = {label: 3 for _, label in figures.SIMILARITY_GROUPS}
# Share of its slot a left-column panel's ink must span vertically. The artwork rules put the
# target at 92%; the floor sits just under it so a panel that drifts is caught before a reader
# sees the band, without failing on a pixel of renderer rounding.
SLOT_FILL_FLOOR = 0.90
# Cohort-scale source partition for the composite builder.
_FUNNEL = {
    "rows": 3_141_116,
    "microbial": 2_200_000,
    "viral": 316,
    "human": 140_000,
    "plants": 25_000,
    "fungi": 5_000,
    "eukaryota": 30_000,
    "no_uniref_hit": 500_000,
    "broad_lca": 200_000,
    "incomplete_evidence": 40_800,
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


def _taxonomy_peptides(frame: pd.DataFrame) -> pd.DataFrame:
    """Give layout fixtures explicit source annotations and search contributions."""
    frame = frame.copy()
    if "source_group" not in frame:
        frame["source_group"] = "microbial"
    if "status" not in frame:
        frame["status"] = np.where(frame["source_group"].eq("unresolved"), "complete_no_hit", "complete_hit")
    if "outside_catalogue" not in frame:
        frame["outside_catalogue"] = False
    if "norm" in frame:
        return frame
    frame = frame.assign(
        norm=[f"PEPTIDE{index}" for index in range(len(frame))],
        catalogue=True,
        appended=False,
        catalogue_only=True,
        an_only_species=False,
        uniref_hit=True,
        uhgp90_hit=True,
    )
    for rank in figures.RANKS:
        if rank not in frame:
            frame[rank] = pd.NA
        frame[f"{rank}_taxid"] = pd.array(
            [None if code == -1 else code + 1 for code in pd.factorize(frame[rank])[0]],
            dtype="Int64",
        )
    return frame


@pytest.fixture
def gapped_taxonomy() -> pd.DataFrame:
    """Named descendants can exist without a named intermediate ancestor."""
    rows = [dict.fromkeys(figures.RANKS, pd.NA) for _ in range(5)]
    rows[0].update(domain="D", phylum="P", genus="G", species="G one")
    rows[1].update(phylum="P", species="G two")
    rows[2].update(domain="D", genus="G")
    rows[3]["domain"] = "D"
    return _taxonomy_peptides(pd.DataFrame(rows))


def test_taxonomy_contributions_count_overlap_once_and_keep_an_minus_marker_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(figures.TREE_CAPS, "species", 5)
    lca = _taxonomy_peptides(
        pd.DataFrame(
            {
                "phylum": ["P"] * 8,
                "genus": ["G"] * 8,
                "species": [
                    "G shared",
                    "G shared",
                    "G shared",
                    "G novel",
                    "G reference",
                    "G reference",
                    "G human",
                    "G contaminant",
                ],
            }
        )
    )
    lca["catalogue"] = [True, True, False, False, True, False, True, True]
    lca["appended"] = [False, True, True, True, False, True, False, False]
    lca["catalogue_only"] = lca["catalogue"] & ~lca["appended"]
    lca["an_only_species"] = [False, False, False, True, False, False, False, False]

    root = figures._build_taxonomy_tree(lca)
    leaves = {node.name: node for node in figures._tree_leaves(root)}
    assert (root.n_catalogue, root.n_appended, root.n_peptides) == (4, 4, 8)
    assert (leaves["G shared"].n_catalogue, leaves["G shared"].n_appended) == (1, 2)
    novel_label = figures._tree_leaf_label(leaves["G novel"])
    assert "*" in novel_label
    reference_label = figures._tree_leaf_label(leaves["G reference"])
    assert "*" not in reference_label
    assert all("†" not in figures._tree_leaf_label(leaf) for leaf in leaves.values())


def test_taxonomy_key_has_no_marker_note_without_an_minus_comparison() -> None:
    lca = _taxonomy_peptides(pd.DataFrame({"phylum": ["P"], "genus": ["G"], "species": ["G s"]}))
    lca["an_only_species"] = pd.array([pd.NA], dtype="boolean")
    fig = figures._taxonomy_legend_figure(figures._build_taxonomy_tree(lca))
    assert not any(text.get_gid() == "taxonomy-legend-markers" for text in fig.texts)
    assert not any("†" in text.get_text() for text in fig.texts)
    plt.close(fig)


def test_taxonomy_keeps_homonymous_species_separate_by_ncbi_identity() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame(
            {
                "phylum": ["P", "P"],
                "genus": ["G", "G"],
                "species": ["G same", "G same"],
            }
        )
    )
    lca["species_taxid"] = pd.array([100, 200], dtype="Int64")
    lca.loc[1, ["catalogue", "appended", "catalogue_only", "an_only_species"]] = [False, True, False, True]

    leaves = figures._tree_leaves(figures._build_taxonomy_tree(lca))
    assert len(leaves) == 2
    assert sorted((leaf.n_catalogue, leaf.n_appended) for leaf in leaves) == [(0, 1), (1, 0)]
    assert sum(leaf.n_an_only_species for leaf in leaves) == 1


def test_species_labels_preserve_bracketed_genus_identity() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame({"phylum": ["Bacillota"], "genus": ["[Ruminococcus]"], "species": ["[Ruminococcus] lactaris"]})
    )
    leaf = figures._tree_leaves(figures._build_taxonomy_tree(lca))[0]
    assert figures._species_row_label(leaf.name) == "[R.] lactaris"
    assert figures._tree_leaf_label(leaf).startswith("[R.] lactaris ·")


def test_small_an_only_lineage_survives_every_cap_and_pools_remain_accounted() -> None:
    rows = [
        {"phylum": f"P{index}", "genus": f"G{index}", "species": f"G{index} common"}
        for index in range(figures.TREE_CAPS["phylum"] + 2)
        for _ in range(20)
    ]
    rows.extend({"phylum": "Novel", "genus": "Small", "species": f"Small novel{index}"} for index in range(8))
    lca = _taxonomy_peptides(pd.DataFrame(rows))
    novel = lca["phylum"].eq("Novel")
    lca.loc[novel, ["catalogue", "appended", "catalogue_only", "an_only_species"]] = [False, True, False, True]
    source_groups = ["microbial", "plants", "fungi", "human", "viral", "eukaryota", "unresolved"]
    lca["source_group"] = [source_groups[code % len(source_groups)] for code in pd.factorize(lca["phylum"])[0]]
    root = figures._build_taxonomy_tree(lca)
    leaves = figures._tree_leaves(root)
    named_new = [leaf for leaf in leaves if not leaf.pooled and leaf.n_an_only_species]
    pooled_new = [leaf for leaf in leaves if leaf.pooled and leaf.n_an_only_species]

    assert named_new
    assert all(leaf.n_catalogue == 0 for leaf in named_new)
    assert sum(leaf.n_an_only_species for leaf in leaves) == 8
    assert sum(leaf.n_appended for leaf in leaves) == 8
    assert len(pooled_new) == 1
    assert sum(leaf.n_peptides for leaf in leaves) == len(lca)
    assert sum(leaf.n_catalogue for leaf in leaves) == int(lca["catalogue"].sum())


def test_taxonomy_rejects_duplicate_peptides_and_double_counted_overlap() -> None:
    lca = _taxonomy_peptides(pd.DataFrame({"phylum": ["P"], "genus": ["G"], "species": ["G s"]}))
    with pytest.raises(ValueError, match="one row"):
        figures._build_taxonomy_tree(pd.concat([lca, lca], ignore_index=True))
    lca[["appended", "catalogue_only"]] = True
    with pytest.raises(ValueError, match="exclude appended"):
        figures._build_taxonomy_tree(lca)


def test_paired_taxonomy_bars_share_one_log1p_scale_including_zero() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame(
            {
                "phylum": ["P"] * 4,
                "genus": ["G"] * 4,
                "species": ["G shared"] * 3 + ["G novel"],
            }
        )
    )
    lca["catalogue"] = [True, True, False, False]
    lca["appended"] = [False, True, True, True]
    lca["catalogue_only"] = lca["catalogue"] & ~lca["appended"]
    lca["an_only_species"] = [False, False, False, True]
    root = figures._build_taxonomy_tree(lca)
    geometry = figures._tree_geometry(1.0)
    slot = figures._place_tree(root, geometry)
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    figures._draw_tree_bars(ax, figures._tree_leaves(root), geometry, slot, lambda _: "#000000", 2)
    heights = [patch.get_height() for patch in ax.patches]
    assert heights == pytest.approx(
        [
            geometry.bar_span * np.log1p(1) / np.log1p(2),
            geometry.bar_span,
            0,
            geometry.bar_span * np.log1p(1) / np.log1p(2),
        ]
    )
    assert [to_hex(patch.get_facecolor()) for patch in ax.patches] == [
        figures.ASSIGNMENT_BASIS_FILL,
        figures.ASSIGNMENT_ALPHANOVO_FILL,
        figures.ASSIGNMENT_BASIS_FILL,
        figures.ASSIGNMENT_ALPHANOVO_FILL,
    ]
    plt.close(fig)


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
                "Probability": "1.0",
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
                "Probability": "1.0",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


@pytest.mark.parametrize("arm", [figures.UHGP90_STANDARD_SEARCH_ARM, figures.UHGP90_SEARCH_ARM])
def test_assignment_counts_gate_probability_before_spectrum_and_source_deduplication(tmp_path: Path, arm: str) -> None:
    path = _write_perrun_psm(tmp_path / "psm.tsv", "run_a", [], ["PEPTIDEK"])
    frame = pd.read_csv(path, sep="\t", dtype=str)
    frame.loc[0, "Probability"] = "0.99"
    low = frame.iloc[0].copy()
    low["Probability"] = "0.989"
    low["Protein"] = f"{figures.PREDICTION_TAG}low"
    pd.concat([low.to_frame().T, frame], ignore_index=True).to_csv(path, sep="\t", index=False)
    row, sequences = figures._run_assignment_counts("run_a", arm, path, figures.UHGP90_STANDARD_SEARCH_ARM)
    assert row["accepted_spectra"] == 1
    assert row["basis_spectra"] == 1
    assert row["appended_spectra"] == 0
    assert sequences == {"basis": {"PEPTIDEK"}, "appended": set()}


def test_prediction_conversion_support_requires_qualifying_probability_before_accession_deduplication(
    tmp_path: Path,
) -> None:
    path = tmp_path / "psm.tsv"
    pd.DataFrame(
        {
            "Protein": [
                f"{figures.PREDICTION_TAG}1",
                f"{figures.PREDICTION_TAG}1",
                f"{figures.PREDICTION_TAG}2",
                "catalogue",
            ],
            "Probability": ["0.989", "0.99", "0.989", "1.0"],
        }
    ).to_csv(path, sep="\t", index=False)
    assert figures._supported_entry_count(path) == 1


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


def test_package_figure_replaces_search_counts_without_retaining_obsolete_supplements(tmp_path: Path) -> None:
    summary = tmp_path / "summary"
    summary.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    for name in package_mapping_figures.DATA_NAMES:
        (data / name).write_bytes(b"fresh taxonomy")
    assignment_name = f"{figures.UHGP90_ASSIGNMENTS_STEM}.csv"
    assignment_path = tmp_path / assignment_name
    figures._pooled_assignment_table(_ASSIGNMENTS, "uhgp90_standard", "uhgp90").to_csv(assignment_path, index=False)
    (summary / assignment_name).write_text("old cohort counts")
    stale_names = [
        "prediction_conversion.csv",
        "prediction_conversion_nbt.svg",
        f"{figures.UHGP90_ASSIGNMENTS_STEM}_by_run.csv",
        "fig5_attribution_tiers.csv",
        "FIGURE_LAYOUT_PROVENANCE.json",
    ]
    for name in stale_names:
        (summary / name).write_text("old cohort")
    unrelated = summary / "unrelated.csv"
    unrelated.write_text("preserve me")

    names = package_mapping_figures._copy_figure_data(
        data, summary, {assignment_name: package_mapping_figures.runner.identity(assignment_path)}
    )

    assert figures._read_search_assignments(summary / assignment_name) == _ASSIGNMENTS
    assert all(not (summary / name).exists() for name in stale_names)
    assert unrelated.read_text() == "preserve me"
    assert unrelated.name not in names


def test_package_figure_template_survives_canonical_rerender(tmp_path: Path) -> None:
    summary = tmp_path / "summary"
    summary.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    current = summary / "fig5_peptide_lca.parquet"
    current.write_bytes(b"historical figure data")
    provenance = tmp_path / "FIGURES_PROVENANCE.json"
    provenance.write_text("historical provenance")
    layout = {
        "source_figure_provenance": package_mapping_figures.runner.identity(provenance),
        "inputs": {current.name: package_mapping_figures.runner.identity(current)},
        "outputs": {current.name: package_mapping_figures.runner.identity(current)},
    }
    layout_path = summary / "FIGURE_LAYOUT_PROVENANCE.json"
    package_mapping_figures.runner.write_json(layout_path, layout)
    package_mapping_figures._check_template(layout, summary, summary)
    baseline = package_mapping_figures._baseline_layout(layout, work)
    saved = Path(baseline["path"]).read_bytes()

    for content in (b"first new cohort", b"second new cohort"):
        current.write_bytes(content)
        updated = {
            **layout,
            "baseline_layout": baseline,
            "inputs": {current.name: package_mapping_figures.runner.identity(current)},
            "outputs": {current.name: package_mapping_figures.runner.identity(current)},
        }
        package_mapping_figures.runner.write_json(layout_path, updated)
        package_mapping_figures._check_template(updated, summary, summary)
        assert package_mapping_figures._baseline_layout(updated, work) == baseline
        assert Path(baseline["path"]).read_bytes() == saved
        assert package_mapping_figures.runner.read_json(baseline["path"]) == layout

    Path(baseline["path"]).write_text("tampered baseline")
    with pytest.raises(ValueError, match="Frozen size changed"):
        package_mapping_figures._check_template(updated, summary, summary)


def test_package_figure_preserves_self_source_assignments_on_repeated_copy(tmp_path: Path) -> None:
    summary = tmp_path / "summary"
    summary.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    assignment_name = f"{figures.UHGP90_ASSIGNMENTS_STEM}.csv"
    assignment_path = summary / assignment_name
    figures._pooled_assignment_table(_ASSIGNMENTS, "uhgp90_standard", "uhgp90").to_csv(assignment_path, index=False)
    by_run_name = f"{figures.UHGP90_ASSIGNMENTS_STEM}_by_run.csv"
    (summary / by_run_name).write_text("sample,arm,accepted_spectra\nrun_a,AN+,1120000\n")
    records = {name: package_mapping_figures.runner.identity(summary / name) for name in (assignment_name, by_run_name)}

    for content in (b"first taxonomy", b"updated taxonomy"):
        for name in package_mapping_figures.DATA_NAMES:
            (data / name).write_bytes(content)
        package_mapping_figures._copy_figure_data(data, summary, records)
        assert figures._read_search_assignments(assignment_path) == _ASSIGNMENTS
        for name, record in records.items():
            assert package_mapping_figures.runner.identity(summary / name) == record
        for name in package_mapping_figures.DATA_NAMES:
            assert (summary / name).read_bytes() == content

    assignment_path.write_text("tampered counts")
    for name in package_mapping_figures.DATA_NAMES:
        (data / name).write_bytes(b"must not publish after tampering")
    with pytest.raises(ValueError, match="Frozen size changed"):
        package_mapping_figures._copy_figure_data(data, summary, records)
    assert (summary / package_mapping_figures.DATA_NAMES[0]).read_bytes() == b"updated taxonomy"


def test_package_figure_rejects_tampered_current_artwork_before_rerender(tmp_path: Path) -> None:
    current = tmp_path / "fig5.svg"
    current.write_text("validated artwork")
    provenance = tmp_path / "FIGURES_PROVENANCE.json"
    provenance.write_text("historical provenance")
    layout = {
        "source_figure_provenance": package_mapping_figures.runner.identity(provenance),
        "inputs": {},
        "outputs": {current.name: package_mapping_figures.runner.identity(current)},
    }
    baseline = package_mapping_figures._baseline_layout(layout, tmp_path)
    layout["baseline_layout"] = baseline
    current.write_text("tampered")
    with pytest.raises(ValueError, match="Frozen size changed"):
        package_mapping_figures._check_template(layout, tmp_path, tmp_path)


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
    assert set(zip(similarity["sample_a"], similarity["sample_b"], strict=True)) == {
        ("TechnicalReplicates_1", "TechnicalReplicates_2"),
        ("TechnicalReplicates_1", "TechnicalReplicates_3"),
        ("TechnicalReplicates_2", "TechnicalReplicates_3"),
    }
    all_peptides = similarity[
        (similarity["sample_a"] == "TechnicalReplicates_1") & (similarity["sample_b"] == "TechnicalReplicates_2")
    ]["jaccard"].item()
    assert all_peptides == pytest.approx(1 / 3)


def test_tree_children_sum_to_the_rows_that_reach_the_next_rank() -> None:
    """Lineages stopping at a parent's rank have no child, so a parent is an upper bound."""
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 6 + ["Bacteroidota", None],
            "genus": ["Blautia_A"] * 4 + ["Roseburia", None, "Bacteroides", None],
            "species": ["Blautia_A wexlerae", "Blautia_A faecis", "Blautia_A luti", None, None, None, None, None],
        }
    )
    hub = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

    assert hub.n_peptides == 7, "rows without a phylum never enter the tree"
    for node in figures._walk_tree(hub):
        if not node.children:
            continue
        drawn = sum(child.n_peptides for child in node.children)
        assert drawn <= node.n_peptides
        if node.rank == "root":
            assert drawn == node.n_peptides
    phylum = hub.children[0]
    assert phylum.n_peptides == 6
    assert sum(child.n_peptides for child in phylum.children) == 5


def _synthetic_overview_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames with long taxon names to exercise the taxonomy rim-label fit."""
    similarity = pd.DataFrame(
        [{"group": group, "jaccard": value} for value in (0.5, 0.4) for _, group in figures.SIMILARITY_GROUPS]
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
                        "source_group": "microbial",
                    }
                ] * (10 - species_index)
    for group, count in (
        ("unresolved", 50),
        ("human", 20),
        ("plants", 10),
        ("fungi", 5),
        ("eukaryota", 3),
        ("viral", 1),
    ):
        rows.extend(
            {
                "phylum": None if group == "unresolved" else f"{group} phylum",
                "genus": None if group == "unresolved" else f"{group} genus",
                "species": None if group == "unresolved" else f"{group} species",
                "source_group": group,
            }
            for _ in range(count)
        )
    micro = _taxonomy_peptides(pd.DataFrame(rows))
    unresolved = micro.index[micro["source_group"].eq("unresolved")]
    micro.loc[unresolved[20:40], "status"] = "complete_hit"
    micro.loc[unresolved[40:], "status"] = "incomplete_search_known_hits"
    specificity = figures._taxonomy_specificity_summary(micro)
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
    with figures._manuscript_style():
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

    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)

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


def test_composite_stamps_panel_letters_in_reading_order() -> None:
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)

    letters = [text for text in fig.texts if (text.get_gid() or "").startswith("panel-letter:")]
    assert [text.get_text() for text in letters] == list("abcdef")
    plt.close(fig)


def test_taxonomy_key_stays_below_tree_in_its_own_column() -> None:
    similarity, specificity, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(micro)
    with figures._manuscript_style():
        fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tree = next(ax for ax in fig.axes if ax.name == "polar")
        footer_right = max(
            ax.get_window_extent(renderer).x1
            for ax in fig.axes
            if ax.get_gid() in ("provenance-panel", "specificity-panel")
        )
        lowest_label = min(text.get_window_extent(renderer).y0 for text in tree.texts)
        key = [*fig.legends, *[text for text in fig.texts if (text.get_gid() or "").startswith("taxonomy-legend-")]]
        for artist in key:
            box = artist.get_window_extent(renderer)
            assert box.x0 > footer_right
            assert box.x1 <= fig.bbox.x1
            assert box.y0 >= 0
            assert box.y1 < lowest_label
        key_top = max(artist.get_window_extent(renderer).y1 for artist in key)
        clearance_mm = (lowest_label - key_top) / fig.dpi * 25.4
        line_mm = figures._text_extent_mm("Hg", plot_settings.font_sizes["small"], 1.0)[1]
        assert line_mm <= clearance_mm <= 1.5 * line_mm
        legend_boxes = [legend.get_window_extent(renderer) for legend in fig.legends]
        for left, right in itertools.pairwise(legend_boxes):
            assert left.x1 < right.x0 or left.y0 > right.y1
        for legend, box in zip(fig.legends, legend_boxes, strict=True):
            title_box = legend.get_title().get_window_extent(renderer)
            labels = [text.get_window_extent(renderer) for text in legend.get_texts()]
            assert title_box.x0 >= box.x0
            assert title_box.x1 <= box.x1
            assert min(title_box.y0 - label.y1 for label in labels) > 0
        markers = next(text for text in fig.texts if text.get_gid() == "taxonomy-legend-markers")
        marker_box = markers.get_window_extent(renderer)
        assert marker_box.x0 == pytest.approx(legend_boxes[-1].x0)
        assert marker_box.y1 < legend_boxes[-1].y0
        labels = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
        for node in root.children:
            if not node.pooled:
                assert any(figures._display_taxon(node.name) in label for label in labels)
        assert _colliding_labels(fig) == []
        assert fig.get_figwidth() * 25.4 == pytest.approx(plot_settings.preset_sizes["1"])
        assert fig.get_figheight() * 25.4 <= figures.MAX_FIGURE_HEIGHT_MM
    plt.close(fig)


def test_replicate_panel_is_descriptive_without_p_values_or_stars() -> None:
    similarity, _, _ = _synthetic_overview_frames()
    fig, ax = plt.subplots()
    figures._draw_source_similarity(ax, similarity)

    annotations = {text.get_text() for text in ax.texts}
    assert annotations.isdisjoint({"*", "**", "***", "ns"})
    assert not any("p =" in text.lower() or "vs tech" in text.lower() for text in annotations)
    plt.close(fig)


def test_assignment_panel_counts_unique_peptides_without_a_spectrum_facet() -> None:
    fig, ax = plt.subplots()
    figures._draw_search_assignments(ax, _ASSIGNMENTS)

    totals = {}
    for patch in ax.patches:
        totals[patch.get_x()] = totals.get(patch.get_x(), 0) + patch.get_height()
    assert list(totals.values()) == [25_000, 112_000]
    assert not ax.child_axes
    plt.close(fig)


def test_assignment_key_sits_under_panel_b_title_inside_the_row_b_band() -> None:
    """Panel b's fill key is drawn in the band above the row-b axes, not on a separate page."""
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
    provenance = figures._provenance_summary(figures._source_counts(micro))
    height_mm = fig.get_figheight() * 25.4
    slots = figures._overview_slots(specificity, provenance, height_mm)
    boxes = figures._overview_column_boxes(slots, specificity, provenance, height_mm)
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
    row_top = sum(slots["similarity"]) - figures.OVERVIEW_TITLE_MM / height_mm
    inverse = fig.transFigure.inverted()
    for artist in [*labels, *swatches]:
        box = artist.get_window_extent(renderer).transformed(inverse)
        assert box.y0 >= axes_top
        assert box.y1 <= row_top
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
    mapping = tmp_path / figures.species_contribution.DIRECTORY
    mapping.mkdir(parents=True)
    reference = mapping / "reference.faa"
    reference.write_text(">UniRef100_fixture TaxID=2\nPEPTIDEK\n")
    figures._write_json_atomic(mapping / "INPUTS.json", {"reference": figures._file_identity(reference)})
    figures._write_json_atomic(mapping / "PLAN.json", {"inputs": figures._file_identity(mapping / "INPUTS.json")})
    figures._write_json_atomic(
        mapping / "MAPPING.json",
        {
            "inputs": figures._file_identity(mapping / "INPUTS.json"),
            "plan": figures._file_identity(mapping / "PLAN.json"),
        },
    )
    source_annotations = mapping / "source_annotations.parquet"
    source_annotations.write_text("norm,source_group,outside_catalogue\nPEPTIDEK,microbial,False\n")
    source_provenance = {"outputs": {"annotations": figures._file_identity(source_annotations)}}
    monkeypatch.setattr(figure_sources, "load_source_provenance", lambda _root: source_provenance)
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

    def reader(
        _root: Path,
        arm: str,
        *,
        require_current_producer: bool,
        analysis_identity: dict,
    ) -> dict[str, SimpleNamespace]:
        return {"run_a": SimpleNamespace(completion=completions[arm])}

    def analysis_identity(_root: Path, *, require_current_producer: bool = True) -> dict:
        return _ANALYSIS_IDENTITY

    monkeypatch.setattr(figures, "validated_run_searches", reader)
    monkeypatch.setattr(figures, "validated_analysis_identity", analysis_identity)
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
        source_annotations=source_annotations,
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
    manifest = figures.validate_figures_provenance(tmp_path, analysis_identity=_ANALYSIS_IDENTITY)
    orphan = summary / "orphan.png"
    orphan.write_text("stale\n")
    removed = figures._prune_unprovenanced_summary(tmp_path, root_provenance, manifest)

    assert removed == [orphan]
    assert not orphan.exists()
    assert fixture.root_output.is_file()
    assert (summary / figures.FIGURES_PROVENANCE_NAME).is_file()
    assert set(manifest["outputs"]) == set(figures.FIGURE_OUTPUT_NAMES)
    assert figures.validate_figures_provenance(tmp_path) == manifest


@pytest.mark.parametrize("artifact_name", ["psm", "search_fasta", "source_annotations"])
def test_figure_provenance_rejects_nested_input_artifact_mutation(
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
    artifact = (
        fixture.source_annotations
        if artifact_name == "source_annotations"
        else fixture.artifacts[(figures.PREDS_SEARCH_ARM, artifact_name)]
    )
    artifact.write_text(artifact.read_text() + "mutation\n")

    with pytest.raises(ValueError):
        figures.validate_figures_provenance(tmp_path)
    assert complete.read_bytes() == complete_before


def test_every_panel_draws_inside_its_own_slot() -> None:
    """The slots have no gap between them, so an overrun lands on a neighbour's content."""
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)

    renderer = fig.canvas.get_renderer()
    slots = figures._overview_slots(
        specificity, figures._provenance_summary(figures._source_counts(micro)), fig.get_figheight() * 25.4
    )
    panel_slots = {**slots, "assignment": slots["similarity"], "provenance": slots["specificity"]}
    panels = ("schematic", "assignment", "similarity", "provenance", "specificity")
    for name in panels:
        ax = next(ax for ax in fig.axes if ax.get_gid() == f"{name}-panel")
        drawn = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        bottom, height = panel_slots[name]
        assert drawn.y0 >= bottom - 1e-9, name
        assert drawn.y1 <= bottom + height + 1e-9, name
    plt.close(fig)


def test_left_column_panels_fill_the_slots_they_were_given() -> None:
    """A panel shorter than the space it was given leaves dead page, because the column is tiled.

    The source comparison and rank ladder reserve the height of their measured labels
    and bars rather than leaving an empty band in a fixed-size plot.

    Measure each panel against its own box, not its slot: the slot also holds headings
    and the violin's wrapped labels, while row c's other panel may be taller.
    """
    similarity, specificity, micro = _synthetic_overview_frames()

    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = int(renderer.width), int(renderer.height)
    provenance = figures._provenance_summary(figures._source_counts(micro))
    height_mm = fig.get_figheight() * 25.4
    slots = figures._overview_slots(specificity, provenance, height_mm)
    boxes = figures._overview_column_boxes(slots, specificity, provenance, height_mm)
    for name, (_, _, _, box_height) in boxes.items():
        ax = next(ax for ax in fig.axes if ax.get_gid() == f"{name}-panel")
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

    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)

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
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))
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


def test_tree_label_scale_shrinks_the_rings_when_the_names_are_long() -> None:
    """A narrower panel spends a larger share of its radius on the same millimetres of text."""
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))
    leaves = figures._tree_leaves(root)

    scales = []
    tree_mm = figures.OVERVIEW_TREE_W * figures.DOUBLE_COLUMN_MM
    for height_mm in (tree_mm, tree_mm / 2):
        fig = plt.figure(figsize=figures.publication_figure_size(tree_mm, height_mm))
        ax = fig.add_axes((0, 0, 1, 1), projection="polar")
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

    hub = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

    named = [node for node in hub.children if not node.pooled]
    pooled = [node for node in hub.children if node.pooled]
    assert len(named) == figures.TREE_CAPS["phylum"]
    assert len(pooled) == 1
    assert pooled[0].n_peptides == 6


def test_tree_drops_children_below_the_parent_share_floor_into_the_pool() -> None:
    """A taxon carrying a handful of rows must not claim an angular slot and a rim label."""
    micro = pd.DataFrame(
        {
            "phylum": ["Bacillota_A"] * 102,
            "genus": ["Blautia_A"] * 100 + ["Sliver", "Sliver_B"],
            "species": [None] * 102,
        }
    )

    hub = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

    genera = hub.children[0].children
    assert [(node.n_peptides, node.pooled) for node in genera] == [(100, False), (2, True)]
    assert genera[0].name == "Blautia_A"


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

    hub = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

    genera = hub.children[0].children
    assert [(node.name, node.n_peptides, node.pooled) for node in genera] == [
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
    hub = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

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
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))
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
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))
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
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))
    leaves = figures._tree_leaves(root)
    tree_mm = figures.OVERVIEW_TREE_W * figures.DOUBLE_COLUMN_MM
    fig = plt.figure(figsize=figures.publication_figure_size(tree_mm, tree_mm))
    ax = fig.add_axes((0, 0, 1, 1), projection="polar")

    figures._draw_taxonomy_tree(
        ax,
        root,
        micro,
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


def test_source_counts_partition_unique_anplus_peptides_and_reject_spectrum_rows() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame(
            {
                "source_group": ["microbial", "viral", "viral", "unresolved", "unresolved", "unresolved", "unresolved"],
                "status": [
                    "complete_hit",
                    "complete_hit",
                    "complete_hit",
                    "complete_no_hit",
                    "complete_hit",
                    "incomplete_search_known_hits",
                    "incomplete_taxonomy",
                ],
            }
        )
    )
    counts = figures._source_counts(lca)

    assert counts == {
        "rows": 7,
        "microbial": 1,
        "viral": 2,
        "human": 0,
        "plants": 0,
        "fungi": 0,
        "eukaryota": 0,
        "no_uniref_hit": 1,
        "broad_lca": 1,
        "incomplete_evidence": 2,
    }
    assert sum(counts[key] for key, _ in figures.SOURCE_BREAKDOWN) == counts["rows"]
    with pytest.raises(ValueError, match="one row per normalized peptide"):
        figures._source_counts(pd.concat([lca, lca.iloc[[1]]], ignore_index=True))
    with pytest.raises(ValueError, match="unknown status"):
        figures._source_counts(lca.assign(status=lca["status"].replace({"incomplete_taxonomy": "unexpected"})))


def test_complete_uniref_hit_cohort_excludes_incomplete_known_hits() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame(
            {
                "source_group": ["microbial", "viral", "unresolved", "unresolved", "unresolved"],
                "status": [
                    "complete_hit",
                    "complete_hit",
                    "complete_hit",
                    "complete_no_hit",
                    "incomplete_search_known_hits",
                ],
            }
        )
    )
    hits = figures._complete_uniref_hits(lca)
    counts = figures._source_counts(hits)
    assert counts["rows"] == 3
    assert counts["microbial"] == counts["viral"] == counts["broad_lca"] == 1
    assert counts["no_uniref_hit"] == counts["incomplete_evidence"] == 0
    assert figures._taxonomy_specificity_summary(hits)["n_peptides"].sum() == 3
    with pytest.raises(ValueError, match="no completed UniRef100"):
        figures._complete_uniref_hits(lca.loc[lca["status"].ne("complete_hit")])


def test_taxonomy_specificity_assigns_each_distinct_peptide_to_deepest_lca() -> None:
    rows = []
    for deepest_rank in [*figures.TAXONOMY_SPECIFICITY_RANKS, "unresolved"]:
        row = {"norm": deepest_rank, "source_group": "microbial", **dict.fromkeys(figures.RANKS, pd.NA)}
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
                {
                    "sample": sample,
                    "norm": f"{species}-{peptide}",
                    "phylum": "Bacillota_A",
                    "species": species,
                    "species_taxid": index + 1,
                    "source_group": "microbial",
                    "outside_catalogue": False,
                    "catalogue": peptide % 2 == 0,
                    "appended": peptide % 2 == 1,
                    "catalogue_only": peptide % 2 == 0,
                    "an_only_species": False,
                }
                for peptide in range(figures.SPECIES_BY_SAMPLE_CAP + 4 - index)
            )
    # A species-unresolved row must not reach the matrix at all.
    rows.append(
        {
            "sample": samples[0],
            "norm": "UNRESOLVED",
            "phylum": "Bacillota_A",
            "species": None,
            "species_taxid": None,
            "source_group": "unresolved",
            "outside_catalogue": False,
            "catalogue": True,
            "appended": False,
            "catalogue_only": True,
            "an_only_species": False,
        }
    )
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
    _, _, micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(_taxonomy_peptides(micro))

    fig, table = figures._species_by_sample_figure(_synthetic_species_rows(), root)

    assert _colliding_labels(fig) == []
    assert len(table) == figures.SPECIES_BY_SAMPLE_CAP + 1
    plt.close(fig)


def test_species_data_panels_have_no_embedded_legends() -> None:
    _, _, overview_micro = _synthetic_overview_frames()
    root = figures._build_taxonomy_tree(_taxonomy_peptides(overview_micro))
    rows = _synthetic_species_rows()
    heatmap, _ = figures._species_by_sample_figure(rows, root)
    dots = figures._species_dotplot_figure(rows, root)

    for fig in (heatmap, dots):
        assert fig.legends == []
        assert all(ax.get_legend() is None for ax in fig.axes)
        plt.close(fig)


def test_species_standalone_legend_exports_readable_files(tmp_path: Path) -> None:
    rows = _synthetic_species_rows()
    figures._species_by_sample_legend(rows, tmp_path / "species_by_sample_legend")
    for suffix in (".pdf", ".svg", ".png"):
        assert (tmp_path / f"species_by_sample_legend{suffix}").is_file()
        assert f"species_by_sample_legend{suffix}" in figures.FIGURE_OUTPUT_NAMES
    left, top, right, bottom = _ink_extent(tmp_path / "species_by_sample_legend.png")
    assert right - left >= SLOT_FILL_FLOOR
    assert bottom - top >= SLOT_FILL_FLOOR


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


def test_publication_preview_preserves_dense_legend_geometry(tmp_path: Path) -> None:
    """Preview rasterization must not clip the last row of a tightly fitted legend."""
    _, _, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_legend_figure(figures._build_taxonomy_tree(micro))
    preview = tmp_path / "taxonomy_preview.png"

    paths = figures.export_matplotlib_publication_figure(fig, tmp_path / "taxonomy", preview=preview)

    height, width = plt.imread(preview).shape[:2]
    edge_error = np.abs(np.subtract(_ink_extent(preview), _ink_extent(paths["png"])))
    assert (edge_error * [width, height, width, height] <= 1).all()
    plt.close(fig)


def test_row_c_panels_align_and_share_no_colour() -> None:
    """Row c's panels align while their cool encodings retain distinct exact colours.

    The source partition and overlapping rank assignments answer different questions.
    Provenance, rank depth and clade identity must retain distinct colour encodings.
    """
    similarity, specificity, micro = _synthetic_overview_frames()
    with figures._manuscript_style():
        fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panels = [
            next(ax for ax in fig.axes if ax.get_gid() == f"{name}-panel") for name in ("provenance", "specificity")
        ]
        for lower, upper in zip(panels, ("assignment", "similarity"), strict=True):
            upper_ax = next(ax for ax in fig.axes if ax.get_gid() == f"{upper}-panel")
            title = next(
                text for text in fig.texts if text.get_gid() == f"panel-letter:{'b' if upper == 'assignment' else 'c'}"
            )
            left = title.get_position()[0] - figures.OVERVIEW_PANEL_LETTER_INSET_MM / figures.DOUBLE_COLUMN_MM
            assert lower.get_position().x0 == pytest.approx(left)
            right = max(axis.get_position().x1 for axis in (upper_ax, *upper_ax.child_axes))
            assert lower.get_position().x1 == pytest.approx(right)
        markers = next(text for text in fig.texts if text.get_gid() == "taxonomy-legend-markers")
        bottoms = [min(text.get_window_extent(renderer).y0 for text in ax.texts) for ax in panels]
        bottoms.append(markers.get_window_extent(renderer).y0)
        assert max(bottoms) - min(bottoms) <= 0.5
        assert (
            0
            <= min(bottoms) / fig.dpi * 25.4
            <= figures._text_extent_mm("Hg", plot_settings.font_sizes["small"], 1.0)[1] / 2
        )
        footer_text = [text for ax in panels for text in ax.texts]
        footer_text.extend(text for legend in fig.legends for text in (*legend.get_texts(), legend.get_title()))
        footer_text.extend(
            text
            for text in fig.texts
            if (text.get_gid() or "").startswith("taxonomy-legend-")
            or text.get_gid() in ("panel-title:provenance", "panel-title:specificity")
        )
        assert {text.get_fontsize() for text in footer_text} == {plot_settings.font_sizes["small"]}
    plt.close(fig)

    provenance_fills = set(figures.SOURCE_COLORS.values())
    depth = set(figures._specificity_colors(specificity))
    clades = set(figures.TREE_PHYLUM_COLORS)
    assert provenance_fills & depth == set()
    assert provenance_fills & clades == set()
    assert depth & clades == set()


def test_provenance_donut_shows_each_hit_category_once() -> None:
    counts = {key: index + 1 for index, (key, _) in enumerate(figures.SOURCE_BREAKDOWN)}
    counts.update(no_uniref_hit=0, microbial=130, broad_lca=85, incomplete_evidence=0)
    counts["rows"] = sum(counts.values())
    provenance = figures._provenance_summary(counts)
    fig, ax = plt.subplots()
    figures._draw_annotated_provenance(ax, provenance, plot_settings.font_sizes["small"])
    wedges = [patch for patch in ax.patches if isinstance(patch, mpl.patches.Wedge)]
    assert len(wedges) == len(provenance)
    assert set(provenance["deepest_lca_rank"]) == {
        "microbial",
        "viral",
        "human",
        "plants",
        "fungi",
        "eukaryota",
        "broad_lca",
    }
    for wedge, row in zip(wedges, provenance.itertuples(index=False), strict=True):
        assert wedge.theta2 - wedge.theta1 == pytest.approx(360 * row.n_peptides / counts["rows"], abs=1e-4)
        assert wedge.get_facecolor() == mpl.colors.to_rgba(figures.SOURCE_COLORS[row.deepest_lca_rank])
    assert {text.get_gid() for text in ax.texts if text.get_gid()} == {
        f"provenance-label:{key}" for key in provenance["deepest_lca_rank"]
    }
    plt.close(fig)


@figures._manuscript_style()
def test_provenance_panel_uses_direct_annotations_and_tree_keeps_bar_key() -> None:
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
    source_counts = figures._source_counts(micro)
    provenance = figures._provenance_summary(source_counts)
    panels = [ax for ax in fig.axes if ax.get_gid() == "provenance-panel"]
    bar_keys = [ax for ax in fig.axes if ax.get_gid() == "tree-bar-key"]

    assert len(panels) == 1
    panel = panels[0]
    labels = {text.get_gid().removeprefix("provenance-label:"): text for text in panel.texts if text.get_gid()}
    assert set(labels) == set(provenance["deepest_lca_rank"])
    assert [text.get_position()[1] for text in labels.values()] == sorted(
        text.get_position()[1] for text in labels.values()
    )
    assert all(
        any(row.display in text.get_text() for text in panel.texts) for row in provenance.itertuples(index=False)
    )

    row_c = figures.OVERVIEW_FOOTER_COLUMNS["provenance"]
    panel_box = panel.get_position()
    assert panel_box.width == pytest.approx(row_c[1])
    height_mm = fig.get_figheight() * 25.4
    panel_height_mm = panel_box.height * height_mm
    specificity_box = figures._overview_column_boxes(
        figures._overview_slots(specificity, provenance, height_mm), specificity, provenance, height_mm
    )["specificity"]
    assert panel_height_mm <= figures._ring_band_mm(specificity, provenance) + 1e-9
    assert specificity_box[3] * height_mm <= figures._ring_band_mm(specificity, provenance) + 1e-9
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_pixels = panel.get_window_extent(renderer)
    for text in (text for text in panel.texts if text.get_gid()):
        text_box = text.get_window_extent(renderer)
        assert text_box.x0 >= panel_pixels.x0
        assert text_box.x1 <= panel_pixels.x1
        assert text_box.y0 >= panel_pixels.y0 - 1e-9
        assert text_box.y1 <= panel_pixels.y1

    assert len(bar_keys) == 1
    plt.close(fig)


def test_named_rank_counts_do_not_invent_missing_ancestors(gapped_taxonomy: pd.DataFrame) -> None:
    """A known species must not manufacture genus, phylum or domain membership."""
    repeated = pd.concat([gapped_taxonomy, gapped_taxonomy.iloc[[0]]], ignore_index=True)
    summary = figures._taxonomy_specificity_summary(repeated)
    assignments = figures._rank_assignment_rows(summary).set_index("deepest_lca_rank")
    expected = {"domain": 3, "phylum": 2, "class": 0, "order": 0, "family": 0, "genus": 2, "species": 2}

    assert assignments["resolved"].to_dict() == expected
    assert assignments["share"].to_dict() == {rank: 100 * count / 5 for rank, count in expected.items()}
    assert int(summary["n_peptides"].sum()) == 5
    assert summary.loc[summary["deepest_lca_rank"] == "unresolved", "n_peptides"].item() == 1
    assert figures._build_taxonomy_tree(gapped_taxonomy).n_peptides == assignments.loc["phylum", "resolved"]

    fig, ax = plt.subplots()
    figures._draw_rank_assignments(ax, summary, plot_settings.font_sizes["small"])
    bars = [patch for patch in ax.patches if isinstance(patch, mpl.patches.Rectangle)]
    widths = np.array([bar.get_width() for bar in bars])
    assert widths / widths.max() == pytest.approx(np.array(list(expected.values())) / 3)
    assert not [patch for patch in ax.patches if isinstance(patch, mpl.patches.Polygon)]
    value_labels = ax.texts[1::2]
    assert len(ax.texts) == 2 * len(bars)
    assert value_labels[0].get_text() == "3 (60.0%)"
    assert value_labels[-1].get_text() == "2 (40.0%)"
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
    """Footer growth takes space from the schematic only down to its layout floor.

    A shorter rank ladder cannot change the schematic's height while the source
    comparison determines the footer height.
    """
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
    height_mm = fig.get_figheight() * 25.4
    plt.close(fig)
    provenance = figures._provenance_summary(figures._source_counts(micro))
    thinner = specificity.iloc[:3].copy()
    slots = figures._overview_slots(specificity, provenance, height_mm)
    assert slots["schematic"][1] == figures._overview_slots(thinner, provenance, height_mm)["schematic"][1]
    assert slots["similarity"][1] == figures._overview_slots(thinner, provenance, height_mm)["similarity"][1]
    span = height_mm * slots["specificity"][1]
    assert span >= figures._ring_band_mm(specificity, provenance)


def test_hub_text_stays_inside_the_root_disc() -> None:
    """The hub's type is at 5 pt, the artwork floor, so the disc must fit the text.

    A block that overruns cannot be shrunk to fit. Its longest line may cross the disc
    outline even though the labels do not collide with one another, which is how this
    shipped once.
    """
    similarity, specificity, micro = _synthetic_overview_frames()
    fig = figures._taxonomy_overview_figure(_SCHEMATIC_RUNS, _ASSIGNMENTS, similarity, specificity, micro)
    fig.canvas.draw()
    tree = next(ax for ax in fig.axes if ax.name == "polar")
    centre = np.asarray(tree.transData.transform((0.0, 0.0)))
    hub_circle = next(line for line in tree.lines if len(line.get_xydata()) == 361)
    radius = np.hypot(*(tree.transData.transform(hub_circle.get_xydata()) - centre).T).mean()
    text = next(t for t in tree.texts if t.get_gid() == "taxonomy-hub")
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


def test_source_colours_are_perceptually_separated() -> None:
    """Source and evidence classes remain distinguishable in the compact bar comparison."""
    palette = figures.SOURCE_COLORS
    assert set(palette) == {key for key, _ in figures.SOURCE_BREAKDOWN}
    lab = _cielab(list(palette.values()))
    for i, j in itertools.combinations(range(len(palette)), 2):
        distance = float(np.linalg.norm(lab[i] - lab[j]))
        pair = f"{list(palette)[i]} vs {list(palette)[j]}"
        assert distance >= 20.0, f"{pair} differ by only {distance:.1f} CIELAB units"


def test_small_viral_phylum_survives_capping_alongside_an_only_species() -> None:
    rows = [
        {"phylum": f"P{index}", "genus": f"G{index}", "species": f"G{index} common", "source_group": "microbial"}
        for index in range(figures.TREE_CAPS["phylum"] + 2)
        for _ in range(20)
    ]
    rows.extend(
        [
            {"phylum": "Viral phylum", "genus": "Virus genus", "species": "Virus species", "source_group": "viral"},
            {"phylum": "AN-only phylum", "genus": "New genus", "species": "New species", "source_group": "microbial"},
        ]
    )
    lca = _taxonomy_peptides(pd.DataFrame(rows))
    lca.loc[lca["species"].eq("New species"), "an_only_species"] = True

    root = figures._build_taxonomy_tree(lca)

    named = {child.name for child in root.children if not child.pooled}
    assert {"Viral phylum", "AN-only phylum"} <= named
    assert sum(child.n_peptides for child in root.children) == len(lca)


def test_viral_rank_counts_keep_peptides_without_inventing_phylum_or_domain() -> None:
    lca = _taxonomy_peptides(
        pd.DataFrame(
            [
                {"source_group": "viral", "phylum": None, "genus": None, "species": "Virus without a phylum"},
                {"source_group": "viral", "phylum": "Uroviricota", "genus": None, "species": None},
                {"source_group": "microbial", "phylum": "Bacillota", "genus": "G", "species": "G s"},
            ]
        )
    )

    summary = figures._taxonomy_specificity_summary(lca)
    ranks = figures._rank_assignment_rows(summary).set_index("deepest_lca_rank")

    assert ranks["resolved"].to_dict() == {
        "domain": 0,
        "phylum": 2,
        "class": 0,
        "order": 0,
        "family": 0,
        "genus": 1,
        "species": 2,
    }
    assert summary["n_peptides"].sum() == 3
    assert figures._source_counts(lca)["viral"] == 2
    assert figures._build_taxonomy_tree(lca).n_peptides == 2
