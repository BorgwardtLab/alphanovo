from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from experiments.peptide_prism import plasma_bcr_panels
from experiments.peptide_prism.plasma_bcr_panels import (
    AIRR_REGIONS,
    CATEGORIES,
    DONORS,
    REGIONS,
    TRACK_EXAMPLES,
    _imgt_positions,
    _load_cdr_counts,
    _load_ig_sharing,
    _load_overlap_tracks,
    _load_retained_counts,
    _load_tracks,
    _overlapping_peptide_spans,
    _residue_ticks,
    _track_from_record,
)


def _legend_labels(figure: Figure) -> list[str]:
    legend = figure.axes[0].get_legend()
    assert legend is not None
    return [text.get_text() for text in legend.get_texts()]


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
    matches_dir = results_dir / "05_bcr_matches"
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
        ).to_parquet(pools_dir / f"pool_S{example.individual:02d}.meta.parquet", index=False)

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
    pd.DataFrame(overlap_records).to_parquet(pools_dir / "pool_S01.meta.parquet", index=False)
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
    pool_path = pools_dir / "pool_S01.meta.parquet"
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


def test_load_cdr_counts_preserves_locus_and_consensus_regions(tmp_path: Path) -> None:
    rows = []
    for donor, locus in zip(DONORS, ("IGH", "IGK", "IGL") * 6, strict=True):
        rows.append(
            {
                "individual": donor,
                "peptide": f"PEPTIDE{donor}",
                "locus": locus,
                "consensus_region": REGIONS[(donor - 1) % len(REGIONS)],
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "cdr_overlap.tsv", sep="\t", index=False)

    counts = _load_cdr_counts(tmp_path)

    assert counts.index.tolist() == ["IGH", "IGK", "IGL"]
    assert counts.columns.tolist() == list(REGIONS)
    assert counts.to_numpy().sum() == len(DONORS)
    assert counts.loc["IGH", "framework"] == 2
    assert counts.loc["IGK", "cdr1"] == 2


def test_load_retained_counts_collapses_il_and_fills_loci(tmp_path: Path) -> None:
    rows = [{"individual": donor, "peptide": f"PEPTIDEI{donor}", "locus": "IGH"} for donor in DONORS]
    rows.extend(
        [
            {"individual": 1, "peptide": "PEPTIDEI", "locus": "IGK"},
            {"individual": 1, "peptide": "PEPTIDEL", "locus": "IGK"},
        ]
    )
    pd.DataFrame(rows).to_csv(tmp_path / "validated_candidates.tsv", sep="\t", index=False)

    counts = _load_retained_counts(tmp_path)

    assert counts.index.tolist() == list(DONORS)
    assert counts.columns.tolist() == ["IGH", "IGK", "IGL", "total"]
    assert counts.loc[1].tolist() == [1, 1, 0, 2]
    assert counts.loc[18].tolist() == [1, 0, 0, 1]


def test_load_ig_sharing_preserves_exact_strings_and_fixed_filters(tmp_path: Path) -> None:
    rows = [
        {"individual": 1, "peptide": "CONSTANT", "score": 0.90, "pep_len": 8, "category": CATEGORIES[0]},
        {"individual": 2, "peptide": "CONSTANT", "score": 0.95, "pep_len": 8, "category": CATEGORIES[0]},
        {"individual": 1, "peptide": "VARIABLE", "score": 0.99, "pep_len": 8, "category": CATEGORIES[1]},
        {"individual": 1, "peptide": "PEPTIDEI", "score": 0.99, "pep_len": 8, "category": CATEGORIES[1]},
        {"individual": 1, "peptide": "PEPTIDEL", "score": 0.99, "pep_len": 8, "category": CATEGORIES[1]},
        {"individual": 1, "peptide": "LOW", "score": 0.89, "pep_len": 8, "category": CATEGORIES[0]},
        {"individual": 1, "peptide": "SHORT", "score": 0.99, "pep_len": 6, "category": CATEGORIES[1]},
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
        ("KKKL", 3, 7),
        ("LCCC", 6, 10),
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
            "IGH": [10] * len(DONORS),
            "IGK": [5] * len(DONORS),
            "IGL": [3] * len(DONORS),
            "total": [18] * len(DONORS),
        },
        index=DONORS,
    )
    sharing = pd.DataFrame(
        [
            {
                "category": category,
                "n_donors": donor,
                "n_peptides": len(DONORS) - donor + 1,
                "unique_peptides": unique_peptides,
                "median_donors": median_donors,
            }
            for category, unique_peptides, median_donors in zip(
                CATEGORIES,
                (120, 80),
                (2.0, 1.0),
                strict=True,
            )
            for donor in DONORS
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


def test_imgt_positions_cover_whole_windows_and_reject_partial_reads() -> None:
    record = _airr_row("read-1")
    cdr2_window = next(window for window in plasma_bcr_panels.IMGT_REGION_WINDOWS if window[0] == "cdr2")
    _region, _label, cdr2_start, cdr2_end = cdr2_window

    # A four-residue CDR2 fills its ten-position IMGT window, so no interior position is empty.
    assert _imgt_positions(record, "EEEE") == tuple(range(cdr2_start, cdr2_end + 1))
    # One residue spans its whole share of the window: 10 positions over 4 residues is 2.5 each,
    # so the first residue occupies positions 56 to 58 inclusive.
    assert _imgt_positions(record, "E") == (cdr2_start, cdr2_start + 1, cdr2_start + 2)
    # A peptide crossing FR2 into CDR2 is placed in both region windows.
    crossing = _imgt_positions(record, "DDEE")
    assert min(crossing) < cdr2_start <= max(crossing)
    # An unannotated region or an absent peptide cannot be placed at all.
    assert _imgt_positions({**record, "cdr3_aa": ""}, "EEEE") == ()
    assert _imgt_positions(record, "WWWW") == ()


def test_run_emits_only_the_six_bcr_data_panels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cdr_counts = pd.DataFrame({"cdr1": [1], "cdr2": [0], "cdr3": [0]})
    retained_counts = pd.DataFrame({"total": [1]})
    monkeypatch.setattr(plasma_bcr_panels, "_load_cdr_counts", lambda _results_dir: cdr_counts)
    monkeypatch.setattr(plasma_bcr_panels, "_load_retained_counts", lambda _results_dir: retained_counts)
    monkeypatch.setattr(plasma_bcr_panels, "_load_ig_sharing", lambda _results_dir: pd.DataFrame())
    monkeypatch.setattr(plasma_bcr_panels, "_load_tracks", lambda _results_dir, _pools_dir: [])
    monkeypatch.setattr(plasma_bcr_panels, "_load_overlap_tracks", lambda _results_dir, _pools_dir: [])
    monkeypatch.setattr(
        plasma_bcr_panels,
        "_load_imgt_coverage",
        lambda _results_dir, _pools_dir: plasma_bcr_panels._ImgtCoverage(
            counts=np.zeros((len(plasma_bcr_panels.LOCI), plasma_bcr_panels.IMGT_POSITIONS), dtype=np.int64),
            mapped=1,
            retained=1,
        ),
    )

    panel = object()
    monkeypatch.setattr(plasma_bcr_panels, "_draw_tracks", lambda _tracks: panel)
    monkeypatch.setattr(plasma_bcr_panels, "_draw_overlap_tracks", lambda _tracks: panel)
    monkeypatch.setattr(plasma_bcr_panels, "_draw_cdr_counts", lambda _counts: panel)
    monkeypatch.setattr(plasma_bcr_panels, "_draw_retained_counts", lambda _counts: panel)
    monkeypatch.setattr(plasma_bcr_panels, "_draw_ig_sharing", lambda _sharing: panel)
    monkeypatch.setattr(plasma_bcr_panels, "_draw_imgt_coverage", lambda _coverage: panel)
    emitted: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        plasma_bcr_panels,
        "save_panel",
        lambda _figure, _out_dir, stem, *, formats: emitted.append((stem, formats)),
    )

    plasma_bcr_panels.run(results_dir=tmp_path, pools_dir=tmp_path, out_dir=tmp_path)

    assert emitted == [
        ("plasma_bcr_cdr_tracks", plasma_bcr_panels.PANEL_FORMATS),
        ("plasma_bcr_overlapping_peptides", plasma_bcr_panels.PANEL_FORMATS),
        ("plasma_bcr_cdr_localization", plasma_bcr_panels.PANEL_FORMATS),
        ("plasma_bcr_retained_by_donor", plasma_bcr_panels.PANEL_FORMATS),
        ("plasma_bcr_ig_germline_sharing", plasma_bcr_panels.PANEL_FORMATS),
        ("plasma_bcr_imgt_coverage", plasma_bcr_panels.PANEL_FORMATS),
    ]
