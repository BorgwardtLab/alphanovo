"""Loading current AlphaNovo prediction CSVs through one filtering contract."""

from pathlib import Path

import pandas as pd
import pytest
from pyprojroot import here

from alphanovo.utils.data import (
    CURRENT_PREDICTION_COLUMNS,
    PredictionFilter,
    read_prediction_dir,
    read_predictions,
)

BEAMED = here() / "tests/test_data/predictions_beamed.csv"
PEPTIDE_COLUMN = "peptide_prediction_detokenized_unmodified"
MODIFIED_COLUMN = "peptide_prediction_detokenized"


@pytest.fixture
def keep_everything() -> PredictionFilter:
    return PredictionFilter(min_score=0.0, min_length=0)


def _write_current_predictions(path: Path, columns: dict[str, list[object]]) -> None:
    frame = pd.DataFrame(columns)
    row_count = len(frame)
    if "spec_idx" not in frame:
        frame["spec_idx"] = range(row_count)
    if "beam_rank" not in frame:
        frame["beam_rank"] = 0
    if MODIFIED_COLUMN not in frame:
        frame[MODIFIED_COLUMN] = frame[PEPTIDE_COLUMN]
    frame.to_csv(path, index=False)


@pytest.mark.parametrize("missing_column", CURRENT_PREDICTION_COLUMNS)
def test_current_schema_is_required(tmp_path: Path, missing_column: str) -> None:
    path = tmp_path / "incomplete_predictions.csv"
    _write_current_predictions(path, {PEPTIDE_COLUMN: ["PEPTIDEK"], "score": [0.99]})
    frame = pd.read_csv(path).drop(columns=[missing_column])
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match=missing_column):
        read_predictions(path, PredictionFilter(min_score=0.0))


def test_lower_beams_never_reach_the_caller(keep_everything: PredictionFilter) -> None:
    """A beam is an alternative reading of one spectrum, not a second detection."""
    frame, counts = read_predictions(BEAMED, keep_everything)

    assert counts.total == 6
    assert counts.top_beam == 4
    assert frame["peptide"].tolist() == ["PEPTIDEK", "ACDEFGHIK", "SHORT", "MNPACDILTTT"]
    assert "PEPTLDEK" not in set(frame["peptide"])


def test_duplicate_top_beams_keep_the_highest_score(keep_everything: PredictionFilter, tmp_path: Path) -> None:
    path = tmp_path / "duplicate_predictions.csv"
    _write_current_predictions(
        path,
        {
            PEPTIDE_COLUMN: ["LOWPEPTIDE", "HIGHPEPTIDE"],
            "score": [0.91, 0.99],
            "spec_idx": [7, 7],
            "beam_rank": [0, 0],
        },
    )

    frame, counts = read_predictions(path, keep_everything)

    assert frame["peptide"].tolist() == ["HIGHPEPTIDE"]
    assert (counts.total, counts.top_beam) == (2, 1)


def test_score_and_length_cuts_are_reported_separately() -> None:
    _frame, counts = read_predictions(BEAMED, PredictionFilter(min_score=0.9, min_length=9))

    assert (counts.total, counts.top_beam, counts.passed_score, counts.kept) == (6, 4, 3, 2)


def test_normalization_collapses_leucine_to_isoleucine(keep_everything: PredictionFilter) -> None:
    """Every consumer joins on this column, so the normalization direction must agree."""
    frame, _counts = read_predictions(BEAMED, keep_everything)

    assert dict(zip(frame["peptide"], frame["peptide_norm"], strict=True))["MNPACDILTTT"] == "MNPACDIITTT"


def test_requiring_bags_names_the_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "run_predictions.csv"
    _write_current_predictions(path, {PEPTIDE_COLUMN: ["PEPTIDEK"], "score": [0.99]})

    with pytest.raises(ValueError, match="sequence_with_bags"):
        read_predictions(path, PredictionFilter(min_score=0.0, require_bags=True))


def test_full_coverage_drops_predictions_carrying_a_bag() -> None:
    frame, _counts = read_predictions(BEAMED, PredictionFilter(min_score=0.0, require_full_coverage=True))

    assert frame["peptide"].tolist() == ["ACDEFGHIK", "SHORT"]


def test_min_resolved_counts_only_letters_outside_bags(tmp_path: Path) -> None:
    path = tmp_path / "run_predictions.csv"
    _write_current_predictions(
        path,
        {
            PEPTIDE_COLUMN: ["ACDEFGHIK", "VHSTATTQK", "HVSTATTQKR"],
            "score": [0.99, 0.99, 0.99],
            "sequence_with_bags": ["ACDEFGHIK", "VHST[AT]TQK", "[HV]STATTQKR"],
        },
    )

    frame, _counts = read_predictions(path, PredictionFilter(min_score=0.9, min_resolved=8))

    assert frame["peptide"].tolist() == ["ACDEFGHIK", "HVSTATTQKR"]


def test_min_resolved_requires_the_bag_column(tmp_path: Path) -> None:
    path = tmp_path / "run_predictions.csv"
    _write_current_predictions(path, {PEPTIDE_COLUMN: ["PEPTIDEK"], "score": [0.99]})

    with pytest.raises(ValueError, match="sequence_with_bags"):
        read_predictions(path, PredictionFilter(min_score=0.0, min_resolved=8))


def test_requesting_an_absent_column_fails_before_reading(keep_everything: PredictionFilter) -> None:
    with pytest.raises(ValueError, match="isolation_window_target_mz"):
        read_predictions(BEAMED, keep_everything, extra_columns=("isolation_window_target_mz",))


def test_precursor_penalty_is_undone_before_the_score_cut(tmp_path: Path) -> None:
    path = tmp_path / "penalised_predictions.csv"
    _write_current_predictions(
        path,
        {
            "score": [-0.05, -0.5],
            PEPTIDE_COLUMN: ["PENALISEDK", "REJECTEDPEPK"],
        },
    )

    kept, _counts = read_predictions(path, PredictionFilter(min_score=0.9, remove_precursor_penalty=True))
    dropped, _counts = read_predictions(path, PredictionFilter(min_score=0.9))

    assert kept["peptide"].tolist() == ["PENALISEDK"]
    assert dropped.empty


def test_unknown_token_placeholders_are_not_peptides(tmp_path: Path) -> None:
    path = tmp_path / "unk_predictions.csv"
    _write_current_predictions(
        path,
        {
            "score": [0.99, 0.99],
            PEPTIDE_COLUMN: ["<unk>GHEALPNR", "GHEALPNRK"],
        },
    )

    frame, counts = read_predictions(path, PredictionFilter(min_score=0.9, min_length=7))

    assert frame["peptide"].tolist() == ["GHEALPNRK"]
    assert counts.non_residue == 1


def test_directory_read_tags_each_row_with_its_run(tmp_path: Path, keep_everything: PredictionFilter) -> None:
    for run in ("run_a", "run_b"):
        _write_current_predictions(
            tmp_path / f"{run}_predictions.csv",
            {PEPTIDE_COLUMN: ["PEPTIDEK"], "score": [0.99]},
        )

    frame = read_prediction_dir(tmp_path, keep_everything)

    assert set(frame["sample"]) == {"run_a", "run_b"}


def test_directory_read_fails_when_the_glob_matches_nothing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no \*_predictions\.csv"):
        read_prediction_dir(tmp_path)
