import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.ptm_holdout_bootstrap import bootstrap_cell, bootstrap_stratum


def _table(rows: dict[str, list], path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_sweepable_table_derives_emitted_from_a_missing_score(tmp_path):
    """A scored export names its unanswered spectra by leaving the score null.

    This is the pre-existing contract for all eleven sweepable models, so it must survive the
    addition of the explicit mask: a regression here silently moves every published interval.
    """
    # Four spectra, two answered (one right), two unanswered.
    _table(
        {
            "species": ["mod_a"] * 4,
            "is_correct": [True, False, False, False],
            "score": [0.9, 0.5, None, None],
        },
        tmp_path / "Scored_cell.csv",
    )

    frame = bootstrap_cell(tmp_path, "cell", replicates=64, seed=1)

    row = frame.set_index("stratum").loc["mod_a"]
    assert row["pep_recall"] == 0.25  # 1 correct / 4 spectra
    assert row["pep_precision"] == 0.5  # 1 correct / 2 answered


def test_correctness_only_table_uses_the_explicit_emitted_mask(tmp_path):
    """A confidence-free export carries the denominator in ``emitted`` instead.

    Falling back to ``score.notna()`` here would raise on the absent column; treating every row
    as answered would instead collapse precision onto recall, which is a wrong number rather
    than a loud failure.
    """
    _table(
        {
            "species": ["mod_a"] * 4,
            "is_correct": [True, False, False, False],
            "emitted": [True, True, False, False],
        },
        tmp_path / "Unscored_cell.csv",
    )

    frame = bootstrap_cell(tmp_path, "cell", replicates=64, seed=1)

    row = frame.set_index("stratum").loc["mod_a"]
    assert row["pep_recall"] == 0.25
    assert row["pep_precision"] == 0.5


def test_both_table_kinds_agree_when_they_describe_the_same_spectra(tmp_path):
    """The two encodings are the same measurement, so they must produce the same interval."""
    scored = {
        "species": ["mod_a"] * 64,
        "is_correct": [True] * 16 + [False] * 48,
        "score": [0.9] * 32 + [None] * 32,
    }
    unscored = {
        "species": ["mod_a"] * 64,
        "is_correct": scored["is_correct"],
        "emitted": [True] * 32 + [False] * 32,
    }
    _table(scored, tmp_path / "Scored_cell.csv")
    _table(unscored, tmp_path / "Unscored_cell.csv")

    frame = bootstrap_cell(tmp_path, "cell", replicates=256, seed=7).set_index("model")

    for column in ("pep_recall", "pep_precision", "pep_recall_lo", "pep_recall_hi"):
        assert frame.loc["Scored", column] == frame.loc["Unscored", column]


def test_correct_without_a_prediction_is_rejected():
    """The three-cell decomposition treats a correct-but-unanswered spectrum as impossible.

    ``MassPrecisionRecall`` only ever counts a match inside the branch that already required a
    non-empty prediction, so such a row means the table is inconsistent. Under-counting recall
    silently would be worse than refusing it.
    """
    with pytest.raises(ValueError, match="marked correct with no prediction"):
        bootstrap_stratum(np.array([True]), np.array([False]), 8, np.random.default_rng(0))
