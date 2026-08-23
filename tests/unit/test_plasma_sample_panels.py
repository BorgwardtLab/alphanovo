import inspect
from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from alphanovo.utils.figures.figure import create_figure
from experiments.plasma.panels import (
    ig_panels,
    panel_output,
    plasma_bcr_panels,
    plasma_private_ig_panels,
    plasma_sample_panels,
    plasma_sankey,
)
from experiments.plasma.panels.plasma_panel_data import DONORS, load_private_ig
from experiments.plasma.panels.plasma_private_ig_panels import (
    _detection_multiplicity,
    _owner_concordance,
    _owner_detection_matrix,
    owner_rank_enrichment,
)
from experiments.plasma.panels.plasma_sample_panels import (
    _distance_groups,
    _draw_search_yield,
    _paired_preparation_minima,
    _peptide_distance_matrix,
    _sample_peptide_sets,
    _search_conversion_summary,
    _search_yield_counts,
    _SearchYieldCounts,
)


@pytest.fixture
def private_ig() -> pd.DataFrame:
    rows = []
    for index, donor in enumerate(DONORS):
        owner_detected = index % 2 == 0
        detected_by = donor if owner_detected else DONORS[(index + 1) % len(DONORS)]
        rows.append(
            {
                "peptide": f"single-{donor}",
                "origin_donors": donor,
                "detected_by": detected_by,
                "n_donors_detected": 1,
                "owner_detected": owner_detected,
            }
        )
    rows.extend(
        [
            {
                "peptide": "single-Ind1-nonowner",
                "origin_donors": "Ind1",
                "detected_by": "Ind2",
                "n_donors_detected": 1,
                "owner_detected": False,
            },
            {
                "peptide": "multi-Ind1-owner",
                "origin_donors": "Ind1",
                "detected_by": "Ind1;Ind2",
                "n_donors_detected": 2,
                "owner_detected": True,
            },
            {
                "peptide": "multi-Ind2-nonowner",
                "origin_donors": "Ind2",
                "detected_by": "Ind3;Ind4",
                "n_donors_detected": 2,
                "owner_detected": False,
            },
        ]
    )
    return pd.DataFrame(rows)


def test_owner_detection_matrix_preserves_orientation_and_counts(private_ig: pd.DataFrame) -> None:
    matrix = _owner_detection_matrix(private_ig)

    assert matrix.index.tolist() == list(DONORS)
    assert matrix.columns.tolist() == list(DONORS)
    assert matrix.to_numpy().sum() == 23
    assert matrix.loc["Ind1", "Ind1"] == 2
    assert matrix.loc["Ind1", "Ind2"] == 2
    assert matrix.loc["Ind2", "Ind3"] == 2
    assert matrix.loc["Ind2", "Ind4"] == 1


def test_owner_rank_enrichment_ranks_and_enrichment_on_a_small_matrix() -> None:
    # Row A's diagonal is its own max (rank 1). Row B's diagonal (2) is beaten by
    # column C's 8 (rank 2). Row C's diagonal is its own max (rank 1).
    matrix = pd.DataFrame(
        [[10, 0, 0], [0, 2, 8], [0, 0, 3]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    result = owner_rank_enrichment(matrix)

    assert result.ranks.tolist() == [1, 2, 1]
    assert result.hit_rate(1) == pytest.approx(2 / 3)
    assert result.hit_rate(2) == pytest.approx(1.0)
    assert result.observed.tolist() == [10.0, 2.0, 3.0]
    assert result.expected.tolist() == pytest.approx([100 / 23, 20 / 23, 33 / 23])
    assert result.fold == pytest.approx(15 / (153 / 23))


def test_private_ig_rejects_inconsistent_detector_counts(tmp_path: Path) -> None:
    data_root = tmp_path / "cohort"
    personal_origins = data_root / "personal_origins"
    personal_origins.mkdir(parents=True)
    table = pd.DataFrame(
        [
            {
                "peptide": "PEPTIDE",
                "origin": "IG",
                "origin_donors": "Ind1",
                "sharing": "private",
                "detected_by": "Ind1",
                "n_donors_detected": 2,
                "owner_detected": True,
            }
        ]
    )
    table.to_csv(personal_origins / "private_concordance.tsv", sep="\t", index=False)

    with pytest.raises(ValueError, match="detector labels disagree"):
        load_private_ig(data_root)
    with pytest.raises(ValueError, match="detector labels disagree"):
        ig_panels.load_concordance(data_root)


def test_ig_panel_loaders_reconstruct_frozen_table_contracts(tmp_path: Path) -> None:
    data_root = tmp_path / "cohort"
    personal_origins = data_root / "personal_origins"
    personal_origins.mkdir(parents=True)
    pd.DataFrame(
        [
            ("human canonical (SwissProt reference)", 10),
            ("human variant - public", 3),
            ("human variant - private", 2),
            ("IG public", 40),
            ("IG private", 10),
            ("unexplained (no searched database)", 50),
        ],
        columns=["stratum", "peptides"],
    ).to_csv(data_root / "cohort_division.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            ("PRIVATE1", "IG", "Ind1", "private", "Ind1", 1, True),
            ("PRIVATE2", "IG", "Ind2", "private", "Ind3", 1, False),
        ],
        columns=[
            "peptide",
            "origin",
            "origin_donors",
            "sharing",
            "detected_by",
            "n_donors_detected",
            "owner_detected",
        ],
    ).to_csv(personal_origins / "private_concordance.tsv", sep="\t", index=False)
    pd.DataFrame(
        [("IG", 1), ("IG", 1), ("IG", 3), ("IG", 18), ("CDS", 1)],
        columns=["origin", "n_donors_origin"],
    ).to_csv(personal_origins / "peptide_origins.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"donor": donor, "neat": 100, "spec": 100, "both": both, "jaccard": both / (200 - both)}
            for donor, both in zip(DONORS, range(70, 88), strict=True)
        ]
    ).to_csv(personal_origins / "prep_replication.tsv", sep="\t", index=False)

    split = ig_panels.load_explained_split(data_root)
    concordance = ig_panels.load_concordance(data_root)
    spread = ig_panels.load_ig_donor_spread(data_root)

    assert [(label, count) for label, count, _ in split.segments] == [
        ("Canonical CDS", 10),
        ("Variant", 5),
        ("IG public", 40),
        ("IG private", 10),
    ]
    assert split.total == 65
    assert split.ig == 50
    assert concordance.n_own == 1
    assert concordance.n_total == 2
    assert concordance.chance == pytest.approx(1 / 18)
    assert concordance.replication_low == pytest.approx(70 / 130)
    assert concordance.replication_high == pytest.approx(87 / 113)
    assert concordance.replication_median == pytest.approx((78 / 122 + 79 / 121) / 2)
    assert spread.index.tolist() == list(range(1, 19))
    assert spread.loc[[1, 3, 18]].tolist() == [2, 1, 1]
    assert spread.sum() == 4


def test_owner_concordance_uses_only_single_donor_detections(private_ig: pd.DataFrame) -> None:
    summary = _owner_concordance(private_ig)

    assert summary.loc["Ind1", "total"] == 2
    assert summary.loc["Ind1", "owner"] == 1
    assert summary.loc["Ind1", "rate"] == pytest.approx(0.5)
    assert summary.loc["Ind2", "total"] == 1
    assert summary.loc["Ind2", "owner"] == 0
    assert summary.loc["Ind2", "rate"] == 0


def test_detection_multiplicity_splits_owner_detection_and_fills_bins(private_ig: pd.DataFrame) -> None:
    counts = _detection_multiplicity(private_ig)

    assert counts.index.tolist() == list(range(1, 19))
    assert counts.columns.tolist() == [False, True]
    assert counts.loc[1].tolist() == [10, 9]
    assert counts.loc[2].tolist() == [1, 1]
    assert counts.loc[3:].to_numpy().sum() == 0
    assert counts.to_numpy().sum() == len(private_ig)


def test_all_peptide_distance_matrix_separates_people_from_preparations() -> None:
    sample_sets = {}
    for donor in DONORS:
        donor_peptides = {"COHORT", f"{donor}-A", f"{donor}-B"}
        sample_sets[(donor, "Neat")] = frozenset({*donor_peptides, f"{donor}-NEAT"})
        sample_sets[(donor, "SPEC")] = frozenset({*donor_peptides, f"{donor}-SPEC"})

    matrix = _peptide_distance_matrix(sample_sets)
    within_donor, between_donor = _distance_groups(matrix)

    assert matrix.shape == (2 * len(DONORS), 2 * len(DONORS))
    assert matrix.index[:4].tolist() == [
        ("Ind1", "Neat"),
        ("Ind1", "SPEC"),
        ("Ind2", "Neat"),
        ("Ind2", "SPEC"),
    ]
    assert matrix.equals(matrix.T)
    assert matrix.to_numpy()[0, 0] == 0
    assert within_donor.max() < between_donor.min()


def test_paired_preparation_is_the_minimum_when_donors_separate() -> None:
    sample_sets = {}
    for donor in DONORS:
        donor_peptides = {"COHORT", f"{donor}-A", f"{donor}-B"}
        sample_sets[(donor, "Neat")] = frozenset({*donor_peptides, f"{donor}-NEAT"})
        sample_sets[(donor, "SPEC")] = frozenset({*donor_peptides, f"{donor}-SPEC"})

    exceptions, paired_max, unpaired_min = _paired_preparation_minima(_peptide_distance_matrix(sample_sets))

    assert exceptions == ()
    assert paired_max < unpaired_min


def test_paired_preparation_minima_names_a_donor_whose_preparations_disagree() -> None:
    sample_sets = {}
    for donor in DONORS:
        donor_peptides = {"COHORT", f"{donor}-A", f"{donor}-B"}
        sample_sets[(donor, "Neat")] = frozenset({*donor_peptides, f"{donor}-NEAT"})
        sample_sets[(donor, "SPEC")] = frozenset({*donor_peptides, f"{donor}-SPEC"})
    # Ind1's SPEC preparation now looks like Ind2 rather than like its own Neat.
    sample_sets[("Ind1", "SPEC")] = frozenset({"COHORT", "Ind2-A", "Ind2-B", "Ind2-SPEC"})

    exceptions, _, _ = _paired_preparation_minima(_peptide_distance_matrix(sample_sets))

    assert 1 in exceptions


@pytest.fixture
def sample_source_root(tmp_path: Path) -> Path:
    data_root = tmp_path / "cohort"
    report_path = data_root / "combined_search_diann" / "report.parquet"
    report_path.parent.mkdir(parents=True)
    alphabet = "ACDEFGHKMNPQRSTVWY"
    manifest_rows = []
    report_rows = []
    for donor_index, donor in enumerate(DONORS):
        runs = {}
        for prep_index, (prep, column) in enumerate((("Neat", "neat_raw"), ("SPEC", "spec_raw"))):
            sample_index = 2 * donor_index + prep_index
            run = f"{donor}_{prep.lower()}"
            runs[column] = f"/raw/{run}.raw"
            peptide = f"PEP{alphabet[sample_index // len(alphabet)]}{alphabet[sample_index % len(alphabet)]}TIDE"
            report_rows.append({"Run": run, "Stripped.Sequence": peptide, "Q.Value": 0.005})
        manifest_rows.append({"donor": donor, **runs})
    report_rows[0]["Stripped.Sequence"] = "pepii"
    pd.DataFrame(manifest_rows).to_csv(data_root / "cohort_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(report_rows).to_parquet(report_path, index=False)
    return data_root


def test_sample_peptide_sets_join_manifest_runs_to_every_cohort_sample(
    sample_source_root: Path,
) -> None:
    sample_sets = _sample_peptide_sets(sample_source_root)

    assert set(sample_sets) == {(donor, prep) for donor in DONORS for prep in ("Neat", "SPEC")}
    assert sample_sets[("Ind1", "Neat")] == {"PEPLL"}
    assert all(len(peptides) == 1 for peptides in sample_sets.values())
    assert len(set(sample_sets.values())) == 2 * len(DONORS)


def test_sample_peptide_sets_rejects_duplicate_manifest_run(sample_source_root: Path) -> None:
    manifest_path = sample_source_root / "cohort_manifest.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t")
    manifest.loc[0, "spec_raw"] = manifest.loc[0, "neat_raw"]
    manifest.to_csv(manifest_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="duplicate DIA run"):
        _sample_peptide_sets(sample_source_root)


def test_sample_peptide_sets_rejects_unknown_report_run(sample_source_root: Path) -> None:
    report_path = sample_source_root / "combined_search_diann" / "report.parquet"
    report = pd.read_parquet(report_path)
    report.loc[0, "Run"] = "unknown"
    report.to_parquet(report_path, index=False)

    with pytest.raises(ValueError, match="DIA runs absent"):
        _sample_peptide_sets(sample_source_root)


def test_sample_peptide_sets_rejects_missing_sample(sample_source_root: Path) -> None:
    report_path = sample_source_root / "combined_search_diann" / "report.parquet"
    report = pd.read_parquet(report_path)
    report.iloc[1:].to_parquet(report_path, index=False)

    with pytest.raises(ValueError, match="non-empty peptide set for every cohort sample"):
        _sample_peptide_sets(sample_source_root)


def test_sample_peptide_sets_rejects_out_of_population_row(sample_source_root: Path) -> None:
    report_path = sample_source_root / "combined_search_diann" / "report.parquet"
    report = pd.read_parquet(report_path)
    report.loc[0, "Q.Value"] = 0.02
    report.to_parquet(report_path, index=False)

    with pytest.raises(ValueError, match="outside the frozen 1% FDR population"):
        _sample_peptide_sets(sample_source_root)


def test_save_panel_closes_figure_after_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    figure, axis = plt.subplots()
    axis.text(0.5, 0.5, "ink", ha="center", va="center")
    figure_number = figure.number
    writes = []

    def record_save(_figure: object, filename: str, _output_dir: str, **_kwargs: object) -> None:
        writes.append(Path(filename).suffix)

    def record_html(_figure: object, output: Path) -> None:
        writes.append(output.suffix)

    monkeypatch.setattr(panel_output, "save_figure", record_save)
    monkeypatch.setattr(panel_output, "_write_svg_html", record_html)
    panel_output.save_panel(figure, tmp_path, "complete")

    assert writes == [".pdf", ".png", ".html"]
    assert not plt.fignum_exists(figure_number)


def test_save_panel_writes_self_contained_svg_html(tmp_path: Path) -> None:
    figure, axis = plt.subplots()
    axis.text(0.5, 0.5, "inline vector", ha="center", va="center")

    panel_output.save_panel(figure, tmp_path, "self_contained", formats=("html",))

    document = (tmp_path / "self_contained.html").read_text()
    assert document.startswith("<!doctype html>")
    assert "<svg " in document
    assert "inline vector" in document
    assert "<link " not in document
    assert "<script" not in document
    assert "<img " not in document


def test_save_panel_html_is_deterministic(tmp_path: Path) -> None:
    def render() -> bytes:
        figure, axm = create_figure(figsize=("0.25", "0.25"))
        axis = axm.next()
        axis.plot([0, 1], [0, 1])
        panel_output.save_panel(figure, tmp_path, "deterministic", formats=("html",))
        return (tmp_path / "deterministic.html").read_bytes()

    assert render() == render()


def test_save_panel_closes_figure_when_formats_are_empty(tmp_path: Path) -> None:
    figure = plt.figure()
    figure_number = figure.number

    with pytest.raises(ValueError, match="at least one output format"):
        panel_output.save_panel(figure, tmp_path, "empty", formats=())

    assert not plt.fignum_exists(figure_number)


def test_save_panel_closes_figure_and_stops_after_export_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    figure, axis = plt.subplots()
    axis.text(0.5, 0.5, "ink", ha="center", va="center")
    figure_number = figure.number
    writes = []

    def fail_second_save(_figure: object, filename: str, _output_dir: str, **_kwargs: object) -> None:
        suffix = Path(filename).suffix
        writes.append(suffix)
        if suffix == ".png":
            raise OSError("synthetic export failure")

    monkeypatch.setattr(panel_output, "save_figure", fail_second_save)
    with pytest.raises(OSError, match="synthetic export failure"):
        panel_output.save_panel(figure, tmp_path, "failed", formats=("pdf", "png", "svg"))

    assert writes == [".pdf", ".png"]
    assert not plt.fignum_exists(figure_number)


def _write_search_conversion_reports(data_root: Path) -> None:
    for index, donor in enumerate(DONORS, start=1):
        report_path = data_root / donor / "dia_search_report.txt"
        report_path.parent.mkdir(parents=True)
        report_path.write_text(
            "DIA Search Report\n"
            "Novel FASTA entries: 1,000\n"
            "Confirmation rate: 99.9%\n"
            f"Confirmed AlphaNovo peptides: {index * 10:,}\n"
        )


def test_search_yield_counts_require_alphanovo_only_protein_groups(tmp_path: Path) -> None:
    data_root = tmp_path / "cohort"
    control_path = data_root / "canonical_control" / "combined_search_diann" / "report.parquet"
    extended_path = data_root / "combined_search_diann" / "report.parquet"
    control_path.parent.mkdir(parents=True)
    extended_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "Global.Q.Value": [0.005, 0.009, 0.02],
            "Stripped.Sequence": ["AIL", "PEPTIDE", "REJECTED"],
            "Protein.Ids": ["sp|P1", "sp|P2", "sp|P3"],
        }
    ).to_parquet(control_path, index=False)
    pd.DataFrame(
        {
            "Q.Value": [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.02],
            "Stripped.Sequence": ["AIL", "ALL", "NOVEL", "AMBIGUOUS", "AMBIGUOUS", "MIXED", "REJECTED"],
            "Protein.Ids": [
                "sp|P1",
                "sp|P1",
                "a|alphanovo_1",
                "a|alphanovo_2",
                "sp|P4",
                "sp|P5;a|alphanovo_3",
                "a|alphanovo_4",
            ],
        }
    ).to_parquet(extended_path, index=False)
    _write_search_conversion_reports(data_root)

    counts = _search_yield_counts(data_root)

    assert counts == _SearchYieldCounts(
        control_identifications=2,
        extended_canonical_identifications=4,
        extended_alphanovo_identifications=2,
        control_peptides=2,
        extended_canonical_peptides=3,
        extended_alphanovo_peptides=1,
        conversion_minimum=0.01,
        conversion_median=0.095,
        conversion_maximum=0.18,
    )


@pytest.mark.parametrize(
    ("novel_fasta_entries", "confirmed_alphanovo_peptides", "error_match"),
    [
        (0, 0, "positive 'Novel FASTA entries'"),
        (100, -1, "between zero and 'Novel FASTA entries'"),
        (100, 101, "between zero and 'Novel FASTA entries'"),
    ],
)
def test_search_conversion_rejects_invalid_count_bounds(
    tmp_path: Path,
    novel_fasta_entries: int,
    confirmed_alphanovo_peptides: int,
    error_match: str,
) -> None:
    _write_search_conversion_reports(tmp_path)
    invalid_report = tmp_path / DONORS[0] / "dia_search_report.txt"
    invalid_report.write_text(
        "DIA Search Report\n"
        f"Novel FASTA entries: {novel_fasta_entries:,}\n"
        f"Confirmed AlphaNovo peptides: {confirmed_alphanovo_peptides:,}\n"
    )

    with pytest.raises(ValueError, match=error_match):
        _search_conversion_summary(tmp_path)


def test_search_yield_panel_labels_both_count_scales() -> None:
    counts = _SearchYieldCounts(
        control_identifications=100,
        extended_canonical_identifications=98,
        extended_alphanovo_identifications=12,
        control_peptides=10,
        extended_canonical_peptides=9,
        extended_alphanovo_peptides=3,
        conversion_minimum=0.504,
        conversion_median=0.546,
        conversion_maximum=0.577,
    )

    figure = _draw_search_yield(counts)
    try:
        assert len(figure.axes) == 2
        assert figure.axes[0].get_ylabel() == "Precursor-run IDs"
        assert figure.axes[1].get_ylabel() == "Unique peptides"
        # Two-line title, and no in-axes legend or conversion note: the panel is a 45.75 mm
        # quarter cell, where the single-line title overran the canvas and the key overlapped the
        # bars. The key is emitted as its own legend panel instead.
        assert figure.axes[0].get_title(loc="left") == "Search-confirmed\nplasma peptides"
        assert figure.axes[0].get_legend() is None
        labels = {text.get_text() for axis in figure.axes for text in axis.texts}
        assert {"100", "110", "10", "12"}.issubset(labels)
        assert {"Spectra", "Sequences"}.issubset(labels)
        assert not any("Conversion:" in label for label in labels)
    finally:
        plt.close(figure)


def test_plasma_commands_share_one_local_default_output_directory() -> None:
    expected = Path("runs/plasma/panels")
    commands = (
        ig_panels.ig_origin_shares,
        ig_panels.ig_donor_concordance,
        ig_panels.ig_donor_spread,
        plasma_bcr_panels.run,
        plasma_private_ig_panels.private_owner_heatmap,
        plasma_private_ig_panels.private_owner_concordance,
        plasma_private_ig_panels.private_detection_multiplicity,
        plasma_sample_panels.prep_replication_matrix,
        plasma_sample_panels.prep_replication,
        plasma_sample_panels.search_yield,
        plasma_sankey.render,
        plasma_sankey.render_grouped,
        plasma_sankey.render_origin_strata_pie,
        plasma_sankey.render_grouped_origins_pie,
        plasma_sankey.render_alphanovo_flow,
        plasma_sankey.render_alphanovo_origins_pie,
    )

    defaults = {inspect.signature(command).parameters["out_dir"].default.default for command in commands}
    assert defaults == {expected}
