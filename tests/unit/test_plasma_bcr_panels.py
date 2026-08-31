from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from experiments.plasma.fasta_match import matched_span, unresolved_region_span
from experiments.plasma.panels import plasma_bcr_panels
from experiments.plasma.panels.plasma_bcr_panels import (
    AIRR_REGIONS,
    CATEGORIES,
    IMGT_STRATA_PATH,
    REGIONS,
    REPERTOIRE_MATCHES_PATH,
    TRACK_EXAMPLES,
    VC_JUNCTION_PATH,
    _imgt_positions,
    _load_cdr_counts,
    _load_ig_sharing,
    _load_imgt_coverage,
    _load_overlap_tracks,
    _load_retained_counts,
    _load_tracks,
    _overlapping_peptide_spans,
    _pair_imgt_positions,
    _residue_ticks,
    _track_from_record,
)
from experiments.plasma.plasma_config import DONOR_INDICES


def _legend_labels(figure: Figure) -> list[str]:
    legend = figure.axes[0].get_legend()
    assert legend is not None
    return [text.get_text() for text in legend.get_texts()]


def _window(region: str) -> tuple[int, int]:
    """IMGT start and end position of one V-DOMAIN region."""
    return next((start, end) for name, _label, start, end in plasma_bcr_panels.IMGT_REGION_WINDOWS if name == region)


def test_panel_paths_follow_current_bcr_stage_contract() -> None:
    assert Path("05_place_regions/peptide_regions.tsv") == IMGT_STRATA_PATH
    assert Path("04_match_repertoires/peptide_matches.tsv") == REPERTOIRE_MATCHES_PATH


def _airr_row(
    sequence_id: str,
    *,
    target_region: str | None = None,
    target_sequence: str | None = None,
    longer: bool = False,
) -> dict[str, object]:
    regions = {
        "fwr1": "AAAA",
        "cdr1": "CCCC",
        "fwr2": "DDDD",
        "cdr2": "EEEE",
        "fwr3": "FFFF",
        "cdr3": "GGGG",
        "fwr4": "HHHHQQ" if longer else "HHHH",
    }
    if target_region is not None:
        assert target_sequence is not None
        regions[target_region] = target_sequence
    return {
        "sequence_id": sequence_id,
        "locus": "IGH",
        "v_call": "IGHV1-1*01,IGHV1-1*02",
        "sequence_alignment_aa": "".join(regions[region] for region in AIRR_REGIONS),
        **{f"{region}_aa": sequence for region, sequence in regions.items()},
    }


@pytest.fixture
def track_sources(tmp_path: Path) -> tuple[Path, Path]:
    results_dir = tmp_path / "results"
    pools_dir = tmp_path / "pools"
    matches_dir = (results_dir / REPERTOIRE_MATCHES_PATH).parent
    matches_dir.mkdir(parents=True)
    pools_dir.mkdir()

    match_rows = []
    for example in TRACK_EXAMPLES:
        sequence_id = f"example_{example.individual}"
        match_rows.append(
            {
                "individual": example.individual,
                "peptide": example.peptide,
                "peptide_il": example.peptide,
                "sequence_id": sequence_id,
            }
        )
        pd.DataFrame(
            [
                _airr_row(
                    sequence_id,
                    target_region=example.expected_region,
                    target_sequence=example.peptide,
                )
            ]
        ).to_parquet(pools_dir / f"Ind{example.individual}.ig.records.parquet", index=False)

    overlap_peptides = ("AACCC", "CCCDD")
    overlap_records = [
        _airr_row("overlap_short"),
        _airr_row("overlap_long", longer=True),
    ]
    match_rows.extend(
        {
            "individual": 1,
            "peptide": peptide,
            "peptide_il": peptide,
            "sequence_id": sequence_id,
        }
        for sequence_id in ("overlap_short", "overlap_long")
        for peptide in overlap_peptides
    )
    pd.DataFrame(overlap_records).to_parquet(pools_dir / "Ind1.ig.records.parquet", index=False)
    pd.DataFrame(match_rows).to_csv(matches_dir / "peptide_matches.tsv", sep="\t", index=False)
    return results_dir, pools_dir


def test_track_loaders_join_matches_to_donor_airr_records(
    track_sources: tuple[Path, Path],
) -> None:
    results_dir, pools_dir = track_sources

    tracks = _load_tracks(results_dir, pools_dir)
    overlap_tracks = _load_overlap_tracks(results_dir, pools_dir)

    assert [(track.individual, track.peptide, track.expected_region) for track in tracks] == [
        (example.individual, example.peptide, example.expected_region) for example in TRACK_EXAMPLES
    ]
    assert all(track.locus == "IGH" and track.v_call == "IGHV1-1" for track in tracks)
    assert len(overlap_tracks) == 1
    overlap_track = overlap_tracks[0]
    assert overlap_track.individual == 1
    assert overlap_track.sequence_id == "overlap_long"
    assert overlap_track.supporting_reads == 2
    assert tuple(span.peptide for span in overlap_track.peptides) == ("AACCC", "CCCDD")
    assert tuple(region for _, _, region in overlap_track.spans) == AIRR_REGIONS


def test_overlap_loader_rejects_missing_airr_record(
    track_sources: tuple[Path, Path],
) -> None:
    results_dir, pools_dir = track_sources
    pool_path = pools_dir / "Ind1.ig.records.parquet"
    records = pd.read_parquet(pool_path)
    records[records["sequence_id"] != "overlap_short"].to_parquet(pool_path, index=False)

    with pytest.raises(ValueError, match="lacks 1 requested AIRR records"):
        _load_overlap_tracks(results_dir, pools_dir)


def test_overlap_loader_enforces_pattern_limit(
    track_sources: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results_dir, pools_dir = track_sources
    monkeypatch.setattr(plasma_bcr_panels, "OVERLAP_PATTERNS_MAX", 0)

    with pytest.raises(ValueError, match="1 distinct overlap patterns; panel limit is 0"):
        _load_overlap_tracks(results_dir, pools_dir)


def test_overlap_panel_renders_empty_current_population() -> None:
    figure = plasma_bcr_panels._draw_overlap_tracks([])
    try:
        labels = [text.get_text() for text in figure.axes[0].texts]
        assert any("No overlapping retained peptides" in label for label in labels)
    finally:
        plt.close(figure)


def test_load_cdr_counts_preserves_locus_and_consensus_regions(tmp_path: Path) -> None:
    rows = []
    for donor, locus in zip(DONOR_INDICES, ("IGH", "IGK", "IGL") * 6, strict=True):
        rows.append(
            {
                "individual": donor,
                "peptide": f"PEPTIDE{donor}",
                "locus": locus,
                "consensus_region": REGIONS[(donor - 1) % len(REGIONS)],
            }
        )
    strata_dir = (tmp_path / IMGT_STRATA_PATH).parent
    strata_dir.mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / IMGT_STRATA_PATH, sep="\t", index=False)

    counts = _load_cdr_counts(tmp_path)

    assert counts.index.tolist() == ["IGH", "IGK", "IGL"]
    assert counts.columns.tolist() == list(REGIONS)
    assert counts.to_numpy().sum() == len(DONOR_INDICES)
    assert counts.loc["IGH", "framework"] == 2
    assert counts.loc["IGK", "cdr1"] == 2


def test_figure4_imgt_loader_places_each_donor_peptide_from_any_matching_record(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    strata_dir = (results_dir / IMGT_STRATA_PATH).parent
    matches_dir = (results_dir / REPERTOIRE_MATCHES_PATH).parent
    ig_fasta_dir = tmp_path / "ig"
    strata_dir.mkdir(parents=True)
    matches_dir.mkdir()
    ig_fasta_dir.mkdir()
    peptide = "PEPTIDENK"
    matched_spelling = "PEPTIDEGGK"
    pd.DataFrame([{"individual": 1, "peptide": peptide, "locus": "IGH"}]).to_csv(
        results_dir / IMGT_STRATA_PATH,
        sep="\t",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "individual": 1,
                "peptide": peptide,
                "sequence_id": "unframed",
                "matched_spelling": matched_spelling,
                "match_layer": "mass_equivalent",
            },
            {
                "individual": 1,
                "peptide": peptide,
                "sequence_id": "placed",
                "matched_spelling": matched_spelling,
                "match_layer": "mass_equivalent",
            },
        ]
    ).to_csv(matches_dir / "peptide_matches.tsv", sep="\t", index=False)
    placed = _airr_row("placed", target_region="cdr3", target_sequence=matched_spelling)
    unframed = {**placed, "sequence_id": "unframed"}
    unframed.update({f"{region}_aa": None for region in AIRR_REGIONS if region != "cdr3"})
    pd.DataFrame([unframed, placed]).to_parquet(ig_fasta_dir / "Ind1.ig.records.parquet", index=False)
    coverage = _load_imgt_coverage(results_dir, ig_fasta_dir)

    assert int(coverage.counts.sum()) > 0


def test_imgt_pair_uses_positions_shared_across_matching_records() -> None:
    peptide = "PEPTIDE"
    rows = pd.DataFrame(
        [
            {"sequence_id": "left", "matched_spelling": peptide, "match_layer": "exact"},
            {"sequence_id": "right", "matched_spelling": peptide, "match_layer": "exact"},
        ]
    )
    left = _airr_row("left", target_region="cdr2", target_sequence=f"AA{peptide}A")
    right = _airr_row("right", target_region="cdr2", target_sequence=f"A{peptide}AA")
    left_positions = set(_imgt_positions(left, peptide, "exact"))
    right_positions = set(_imgt_positions(right, peptide, "exact"))
    expected = tuple(sorted(left_positions & right_positions))
    assert expected
    assert left_positions != right_positions

    observed = _pair_imgt_positions((1, peptide), rows, {"left": left, "right": right})

    assert observed == expected


def test_figure4_imgt_loader_places_vc_prefix_when_airr_read_has_no_frame(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    strata_dir = (results_dir / IMGT_STRATA_PATH).parent
    matches_dir = (results_dir / REPERTOIRE_MATCHES_PATH).parent
    junction_dir = (results_dir / VC_JUNCTION_PATH).parent
    ig_fasta_dir = tmp_path / "ig"
    strata_dir.mkdir(parents=True)
    matches_dir.mkdir()
    junction_dir.mkdir()
    ig_fasta_dir.mkdir()
    peptide = "VAVSSASPTSPK"
    pd.DataFrame([{"individual": 1, "peptide": peptide, "locus": "IGH"}]).to_csv(
        results_dir / IMGT_STRATA_PATH, sep="\t", index=False
    )
    pd.DataFrame(
        [
            {
                "individual": 1,
                "peptide": peptide,
                "sequence_id": "unframed",
                "matched_spelling": peptide,
                "match_layer": "exact",
            }
        ]
    ).to_csv(matches_dir / "peptide_matches.tsv", sep="\t", index=False)
    unframed = _airr_row("unframed", target_region="fwr3", target_sequence=peptide)
    unframed.update({f"{region}_aa": None for region in AIRR_REGIONS if region != "fwr3"})
    pd.DataFrame([unframed]).to_parquet(ig_fasta_dir / "Ind1.ig.records.parquet", index=False)
    pd.DataFrame(
        [
            {
                "individual": 1,
                "peptide": peptide,
                "locus": "IGH",
                "v_residues": 5,
                "dia_confirmed": True,
            }
        ]
    ).to_csv(junction_dir / "junction_peptides.tsv", sep="\t", index=False)

    coverage = _load_imgt_coverage(results_dir, ig_fasta_dir)

    assert coverage.counts[0, -5:].tolist() == [1, 1, 1, 1, 1]


def test_imgt_loader_reports_unplaced_pairs_when_vc_stage_is_absent(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    ig_fasta_dir = tmp_path / "ig"
    (results_dir / IMGT_STRATA_PATH).parent.mkdir(parents=True)
    (results_dir / REPERTOIRE_MATCHES_PATH).parent.mkdir(parents=True)
    ig_fasta_dir.mkdir()
    peptide = "VAVSSASPTSPK"
    pd.DataFrame([{"individual": 1, "peptide": peptide, "locus": "IGH"}]).to_csv(
        results_dir / IMGT_STRATA_PATH, sep="\t", index=False
    )
    pd.DataFrame(
        [
            {
                "individual": 1,
                "peptide": peptide,
                "sequence_id": "unframed",
                "matched_spelling": peptide,
                "match_layer": "exact",
            }
        ]
    ).to_csv(results_dir / REPERTOIRE_MATCHES_PATH, sep="\t", index=False)
    unframed = _airr_row("unframed", target_region="fwr3", target_sequence=peptide)
    unframed.update({f"{region}_aa": None for region in AIRR_REGIONS if region != "fwr3"})
    pd.DataFrame([unframed]).to_parquet(ig_fasta_dir / "Ind1.ig.records.parquet", index=False)

    coverage = _load_imgt_coverage(results_dir, ig_fasta_dir)

    assert coverage.total_pairs == 1
    assert coverage.placed_pairs == 0
    assert coverage.unplaced_pairs == 1
    assert int(coverage.counts.sum()) == 0


def test_load_retained_counts_collapses_il_and_fills_loci(tmp_path: Path) -> None:
    rows = [{"individual": donor, "peptide": f"PEPTIDEI{donor}", "locus": "IGH"} for donor in DONOR_INDICES]
    rows.extend(
        [
            {"individual": 1, "peptide": "PEPTIDEI", "locus": "IGK"},
            {"individual": 1, "peptide": "PEPTIDEL", "locus": "IGK"},
        ]
    )
    pd.DataFrame(rows).to_csv(tmp_path / "donor_specific_peptides.tsv", sep="\t", index=False)

    counts = _load_retained_counts(tmp_path)

    assert counts.index.tolist() == list(DONOR_INDICES)
    assert counts.columns.tolist() == ["IGH", "IGK", "IGL", "total"]
    assert counts.loc[1].tolist() == [1, 1, 0, 2]
    assert counts.loc[18].tolist() == [1, 0, 0, 1]


def test_load_ig_sharing_preserves_exact_strings_at_nine_resolved_residues(tmp_path: Path) -> None:
    rows = [
        {"individual": 1, "peptide": "CONSTANTK", "score": 0.90, "category": CATEGORIES[0], "sequence_with_bags": None},
        {"individual": 2, "peptide": "CONSTANTK", "score": 0.95, "category": CATEGORIES[0], "sequence_with_bags": None},
        {"individual": 1, "peptide": "VARIABLEK", "score": 0.99, "category": CATEGORIES[1], "sequence_with_bags": None},
        {"individual": 1, "peptide": "PEPTIDEIK", "score": 0.99, "category": CATEGORIES[1], "sequence_with_bags": None},
        {"individual": 1, "peptide": "PEPTIDELK", "score": 0.99, "category": CATEGORIES[1], "sequence_with_bags": None},
        {"individual": 1, "peptide": "LOWPEPTIK", "score": 0.89, "category": CATEGORIES[0], "sequence_with_bags": None},
        {"individual": 1, "peptide": "EIGHTPEP", "score": 0.99, "category": CATEGORIES[1], "sequence_with_bags": None},
        {
            "individual": 1,
            "peptide": "VARIABLELONG",
            "score": 0.99,
            "category": CATEGORIES[1],
            "sequence_with_bags": "VARIAB[LELONG]",
        },
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "peptides_classified.parquet", index=False)

    sharing = _load_ig_sharing(tmp_path)

    constant = sharing[sharing["category"] == CATEGORIES[0]].set_index("n_donors")
    variable = sharing[sharing["category"] == CATEGORIES[1]].set_index("n_donors")
    assert constant.loc[2, "n_peptides"] == 1
    assert constant["n_peptides"].sum() == 1
    assert constant["unique_peptides"].iloc[0] == 1
    assert constant["median_donors"].iloc[0] == 2
    assert variable.loc[1, "n_peptides"] == 3
    assert variable["n_peptides"].sum() == 3
    assert variable["unique_peptides"].iloc[0] == 3


def test_track_from_record_uses_il_collapsed_coordinates_and_regions() -> None:
    record = {
        "sequence_alignment_aa": "AAAICCCDDDEEE",
        "locus": "IGK",
        "v_call": "IGKV1-1*01,IGKV1-1*02",
        "fwr1_aa": "AAAI",
        "cdr1_aa": "CCC",
        "fwr2_aa": "DDD",
        "cdr2_aa": "EEE",
    }

    track = _track_from_record(record, peptide="LCCCD", individual=1, expected_region="cdr1")

    assert track is not None
    assert track.peptide_start == 3
    assert track.peptide_end == 8
    assert track.v_call == "IGKV1-1"
    assert track.spans == ((0, 4, "fwr1"), (4, 7, "cdr1"), (7, 10, "fwr2"), (10, 13, "cdr2"))


def test_overlapping_peptide_spans_keeps_only_distinct_intersections() -> None:
    spans = _overlapping_peptide_spans(
        "AAAKKKCCCDDDEEE",
        ("KKKCCC", "CCCDDD", "EEE", "KKKCCC"),
    )

    assert [(span.peptide, span.start, span.end) for span in spans] == [
        ("KKKCCC", 3, 9),
        ("CCCDDD", 6, 12),
    ]


def test_overlapping_peptide_spans_deduplicates_il_equivalent_peptides() -> None:
    spans = _overlapping_peptide_spans(
        "AAAKKKLCCCDDD",
        ("KKKI", "KKKL", "LCCC"),
    )

    assert [(span.peptide, span.start, span.end) for span in spans] == [
        ("KKKI", 3, 7),
        ("ICCC", 6, 10),
    ]


def test_residue_ticks_label_zero_based_coordinates_as_one_based_positions() -> None:
    positions, labels = _residue_ticks(max_length=101, step=50)

    assert positions.tolist() == [0, 50, 100]
    assert labels == ["1", "51", "101"]


def test_track_panels_define_airr_region_and_peptide_encodings(
    track_sources: tuple[Path, Path],
) -> None:
    results_dir, pools_dir = track_sources
    figures = [
        plasma_bcr_panels._draw_tracks(_load_tracks(results_dir, pools_dir)),
        plasma_bcr_panels._draw_overlap_tracks(_load_overlap_tracks(results_dir, pools_dir)),
    ]
    try:
        assert _legend_labels(figures[0]) == [
            "FWR1",
            "CDR1",
            "FWR2",
            "CDR2",
            "FWR3",
            "CDR3",
            "FWR4",
            "Retained peptide",
        ]
        assert _legend_labels(figures[1]) == [
            "FWR1",
            "CDR1",
            "FWR2",
            "CDR2",
            "FWR3",
            "CDR3",
            "FWR4",
        ]
    finally:
        for figure in figures:
            plt.close(figure)


def test_four_peptide_overlap_tracks_have_vertical_clearance() -> None:
    peptides = tuple(
        plasma_bcr_panels._PeptideSpan(f"PEPTIDE{index}", 0, 8 + index)
        for index in range(plasma_bcr_panels.OVERLAP_PATTERNS_MAX)
    )
    tracks = [
        plasma_bcr_panels._OverlapTrack(
            individual=index,
            sequence_id=f"track_{index}",
            locus="IGH",
            v_call="IGHV1-1",
            sequence="A" * 20,
            spans=((0, 20, "fwr1"),),
            peptides=peptides,
        )
        for index in (1, 2)
    ]
    figure = plasma_bcr_panels._draw_overlap_tracks(tracks)
    try:
        axis = figure.axes[0]
        sequence_centres = sorted(
            {
                patch.get_y() + patch.get_height() / 2
                for patch in axis.patches
                if patch.get_height() == pytest.approx(0.24)
            }
        )
        assert len(sequence_centres) == 2
        _, upper_base = sequence_centres
        lower_peptide_tops = [
            patch.get_y() + patch.get_height()
            for patch in axis.patches
            if patch.get_height() == pytest.approx(0.18) and patch.get_y() + patch.get_height() / 2 < upper_base
        ]
        assert max(lower_peptide_tops) < upper_base - 0.12
    finally:
        plt.close(figure)


def test_summary_panels_define_region_locus_and_category_encodings() -> None:
    cdr_counts = pd.DataFrame(
        {region: [10 + index, 8 + index, 6 + index] for index, region in enumerate(REGIONS)},
        index=("IGH", "IGK", "IGL"),
    )
    retained_counts = pd.DataFrame(
        {
            "IGH": [10] * len(DONOR_INDICES),
            "IGK": [5] * len(DONOR_INDICES),
            "IGL": [3] * len(DONOR_INDICES),
            "total": [18] * len(DONOR_INDICES),
        },
        index=DONOR_INDICES,
    )
    sharing = pd.DataFrame(
        [
            {
                "category": category,
                "n_donors": donor,
                "n_peptides": len(DONOR_INDICES) - donor + 1,
                "unique_peptides": unique_peptides,
                "median_donors": median_donors,
            }
            for category, unique_peptides, median_donors in zip(
                CATEGORIES,
                (120, 80),
                (2.0, 1.0),
                strict=True,
            )
            for donor in DONOR_INDICES
        ]
    )
    figures = [
        plasma_bcr_panels._draw_cdr_counts(cdr_counts),
        plasma_bcr_panels._draw_retained_counts(retained_counts),
        plasma_bcr_panels._draw_ig_sharing(sharing),
    ]
    try:
        assert _legend_labels(figures[0]) == ["FWR", "CDR1", "CDR2", "CDR3", "Uncertain"]
        assert _legend_labels(figures[1]) == ["IGH", "IGK", "IGL"]
        assert _legend_labels(figures[2]) == [
            "Ig constant (n=120, median=2)",
            "Ig variable (n=80, median=1)",
        ]
    finally:
        for figure in figures:
            plt.close(figure)


def test_imgt_schematic_names_cdr3_as_the_rearrangement_region() -> None:
    figure, axis = plt.subplots()
    coverage = plasma_bcr_panels._ImgtCoverage(
        counts=np.ones((len(plasma_bcr_panels.LOCI), plasma_bcr_panels.IMGT_POSITIONS), dtype=np.int64),
        total_pairs=1,
        placed_pairs=1,
        unplaced_pairs=0,
    )
    try:
        plasma_bcr_panels.draw_imgt_coverage(axis, coverage)
        labels = {text.get_text() for text in [*figure.texts, *axis.texts]}
        assert "CDR3" in labels
        assert axis.get_title(loc="right") == "CDR3 rearrangement: IGH V-D-J; IGK/IGL V-J"
        assert not {"junction", "junction*", "junction (D)"} & labels
    finally:
        plt.close(figure)


def test_imgt_positions_cover_whole_windows() -> None:
    record = _airr_row("read-1")
    _fwr3_start, fwr3_end = _window("fwr3")

    # Four residues fill FR3's thirty-nine-position window, so no interior position is empty.
    placed = _imgt_positions(record, "DDDDEEEEFFFF", "exact")
    assert placed[-4:] == tuple(range(fwr3_end - 3, fwr3_end + 1))
    assert set(range(_fwr3_start, fwr3_end + 1)) <= set(placed)


def test_a_peptide_is_placed_on_the_spelling_the_repertoire_held() -> None:
    """A mass-equivalent match is placed on the reference spelling."""
    record = _airr_row("read-1")

    assert _imgt_positions(record, "EEEEFFFFW", "exact") == ()
    assert _imgt_positions(record, "EEEEFFFFG", "mass_equivalent") != ()


def test_mass_equivalent_placement_does_not_reapply_the_admission_floor() -> None:
    record = _airr_row("read-1")

    assert _imgt_positions(record, "EEEFFFFGG", "mass_equivalent") != ()


def test_a_bag_pattern_is_placed_on_the_window_it_fills() -> None:
    """A bag matches any window holding its residues, so the span covers pattern width."""
    record = _airr_row("read-1")

    assert _imgt_positions(record, "EEEE[FF]FF", "anchor_bag") != ()
    assert _imgt_positions(record, "EEEEFF[FF]GGGG", "anchor_bag") != ()


def test_a_read_annotated_as_one_region_carries_no_frame() -> None:
    """A read starting past the V gene may carry one region, which pins neither of its ends."""
    record = _airr_row("read-1")
    unframed = {**record, **{f"{region}_aa": None for region in AIRR_REGIONS if region != "fwr3"}}
    unframed["fwr3_aa"] = unframed["sequence_alignment_aa"]

    assert _imgt_positions(unframed, "EEEEFFFFG", "exact") == ()


def test_a_peptide_running_past_the_annotation_places_its_v_domain_residues() -> None:
    record = _airr_row("read-1")
    extended = {**record, "sequence_alignment_aa": str(record["sequence_alignment_aa"]) + "KKKK"}
    fwr4_start, fwr4_end = _window("fwr4")

    positions = _imgt_positions(extended, "HHHHKKKK", "exact")

    assert positions
    assert set(positions) <= set(range(fwr4_start, fwr4_end + 1))


def test_an_unannotated_region_and_an_absent_peptide_cannot_be_placed() -> None:
    record = _airr_row("read-1")

    assert _imgt_positions({**record, "cdr3_aa": ""}, "EEEEFFFFG", "exact") == ()
    assert _imgt_positions(record, "WWWWWWWWW", "exact") == ()


def test_a_spelling_occurring_twice_on_a_read_is_not_placed() -> None:
    """The matching stage records the record, never the offset, so there is no tie-break."""
    assert matched_span("AAAAEEEEFFFFEEEE", "EEEE", "exact") is None
    assert matched_span("AAAAEEEEFFFFGGGG", "EEEE", "exact") == (4, 8)


def test_a_bag_pattern_fitting_two_offsets_is_not_placed() -> None:
    """A bag matches any window holding its residues, which makes a second fit easy to reach."""
    assert unresolved_region_span("EEEEFFEEEEFF", "EEEE[FF]") is None
    assert unresolved_region_span("EEEEFFGGGG", "EEEE[FF]") == (0, 6)
