"""Reading prediction CSVs across inference generations.

The generations differ in which columns they carry, and every panel reads through this
module, so the cases that matter are: a beamed file must not count its lower beams, a file
predating beam ranking must still load, and a caller that needs anchor bags must be told the
column is absent rather than silently analysing nothing.
"""

from pathlib import Path

import pandas as pd
import pytest
from pyprojroot import here

from alphanovo.utils.predictions import (
    PredictionFilter,
    PredictionSchema,
    read_prediction_dir,
    read_predictions,
)

BEAMED = here() / "tests/test_data/predictions_beamed.csv"
LEGACY = here() / "tests/test_data/predictions_legacy.csv"


@pytest.fixture
def keep_everything() -> PredictionFilter:
    return PredictionFilter(min_score=0.0, min_length=0)


def test_schema_separates_the_generations() -> None:
    beamed, legacy = PredictionSchema.read(BEAMED), PredictionSchema.read(LEGACY)

    assert (beamed.has_beam_rank, beamed.has_bags, beamed.has_modified) == (True, True, True)
    assert (legacy.has_beam_rank, legacy.has_bags, legacy.has_modified) == (False, False, True)
    assert "beams" in beamed.describe()
    assert "neither" in legacy.describe()


def test_lower_beams_never_reach_the_caller(keep_everything: PredictionFilter) -> None:
    """A beam is an alternative reading of one spectrum, not a second detection."""
    frame, counts, _ = read_predictions(BEAMED, keep_everything)

    assert counts.total == 6
    assert counts.top_beam == 4
    assert frame["peptide"].tolist() == ["PEPTIDEK", "ACDEFGHIK", "SHORT", "MNPACDILTTT"]
    assert "PEPTLDEK" not in set(frame["peptide"])


def test_a_file_without_beam_ranking_keeps_every_row(keep_everything: PredictionFilter) -> None:
    frame, counts, schema = read_predictions(LEGACY, keep_everything)

    assert not schema.has_beam_rank
    assert counts.total == counts.top_beam == len(frame) == 4


def test_score_and_length_cuts_are_reported_separately() -> None:
    _frame, counts, _ = read_predictions(BEAMED, PredictionFilter(min_score=0.9, min_length=9))

    assert (counts.total, counts.top_beam, counts.passed_score, counts.kept) == (6, 4, 3, 2)


def test_normalization_collapses_leucine_to_isoleucine(keep_everything: PredictionFilter) -> None:
    """Every consumer joins on this column, so the direction has to be the package's."""
    frame, _counts, _ = read_predictions(LEGACY, keep_everything)

    assert dict(zip(frame["peptide"], frame["peptide_norm"], strict=True))["MNPACDILTTT"] == "MNPACDIITTT"


def test_requiring_bags_names_the_missing_column(keep_everything: PredictionFilter) -> None:
    with pytest.raises(ValueError, match="sequence_with_bags"):
        read_predictions(LEGACY, PredictionFilter(min_score=0.0, require_bags=True))


def test_full_coverage_drops_predictions_carrying_a_bag() -> None:
    frame, _counts, _ = read_predictions(BEAMED, PredictionFilter(min_score=0.0, require_full_coverage=True))

    assert frame["peptide"].tolist() == ["ACDEFGHIK", "SHORT"]


def test_min_resolved_counts_only_letters_outside_bags(tmp_path: Path) -> None:
    """The cut is on spectrum evidence, so bag content must not count as resolved.

    ``VHST[AT]TQK`` realizes nine residues but the spectrum resolved only seven; counting
    the bag's letters would let every long guess through and the cut would be a length cut.
    """
    path = tmp_path / "run_predictions.csv"
    path.write_text(
        "peptide_prediction_detokenized_unmodified,score,sequence_with_bags\n"
        "ACDEFGHIK,0.99,ACDEFGHIK\n"
        "VHSTATTQK,0.99,VHST[AT]TQK\n"
        "HVSTATTQKR,0.99,[HV]STATTQKR\n"
    )

    frame, _counts, _ = read_predictions(path, PredictionFilter(min_score=0.9, min_resolved=8))

    assert frame["peptide"].tolist() == ["ACDEFGHIK", "HVSTATTQKR"]


def test_min_resolved_requires_the_bag_column() -> None:
    """A file without patterns cannot say what was resolved, so the cut fails by name."""
    with pytest.raises(ValueError, match="sequence_with_bags"):
        read_predictions(LEGACY, PredictionFilter(min_score=0.0, min_resolved=8))


def test_requesting_an_absent_column_fails_before_reading(keep_everything: PredictionFilter) -> None:
    with pytest.raises(ValueError, match="isolation_window_target_mz"):
        read_predictions(LEGACY, keep_everything, extra_columns=("isolation_window_target_mz",))


def test_precursor_penalty_is_undone_before_the_score_cut(tmp_path: Path) -> None:
    """Only AlphaNovo emits negative scores; the cut must see the corrected value."""
    path = tmp_path / "penalised_predictions.csv"
    pd.DataFrame(
        {
            "score": [-0.05, -0.5],
            "peptide_prediction_detokenized_unmodified": ["PENALISEDK", "REJECTEDPEPK"],
        }
    ).to_csv(path, index=False)

    kept, _counts, _ = read_predictions(path, PredictionFilter(min_score=0.9, remove_precursor_penalty=True))
    dropped, _counts, _ = read_predictions(path, PredictionFilter(min_score=0.9))

    assert kept["peptide"].tolist() == ["PENALISEDK"]
    assert dropped.empty


def test_unknown_token_placeholders_are_not_peptides(tmp_path: Path) -> None:
    """The detokenizer writes ``<unk>`` into the sequence, and it clears every length cut.

    Such a row matches no proteome, so it accumulates in the unmatched pool that the
    dark-peptide counts are read from, and extend_fasta would append it to a search
    database as literal residues.
    """
    path = tmp_path / "unk_predictions.csv"
    pd.DataFrame(
        {
            "score": [0.99, 0.99],
            "peptide_prediction_detokenized_unmodified": ["<unk>GHEALPNR", "GHEALPNRK"],
        }
    ).to_csv(path, index=False)

    frame, counts, _ = read_predictions(path, PredictionFilter(min_score=0.9, min_length=7))

    assert frame["peptide"].tolist() == ["GHEALPNRK"]
    assert counts.non_residue == 1


def test_directory_read_tags_each_row_with_its_run(keep_everything: PredictionFilter) -> None:
    frame = read_prediction_dir(here() / "tests/test_data", keep_everything, pattern="predictions_*.csv")

    assert set(frame["sample"]) == {"predictions_beamed", "predictions_legacy"}


def test_directory_read_fails_when_the_glob_matches_nothing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"no \*_predictions\.csv"):
        read_prediction_dir(tmp_path)
