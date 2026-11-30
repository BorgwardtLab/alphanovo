import numpy as np
import pandas as pd
import pytest

from alphanovo.entrapment.estimators import PanelDiscoveries, panel_discoveries
from alphanovo.entrapment.intervals import mean_fdp_intervals
from alphanovo.utils.bootstrap import BootstrapSettings

SETTINGS = BootstrapSettings(replicates=4000, confidence_level=0.95)
ONE_SET = pd.DataFrame({"q_cut": [0.01]})


def limits(table: pd.DataFrame, estimator: str) -> tuple[float, float]:
    (row,) = table[table.estimator == estimator].itertuples()
    return row.lower, row.upper


def test_shuffled_panels_resample_target_shuffle_pairs_together() -> None:
    # One pair has both members discovered with the shuffle ranked first, the other neither.
    panel = PanelDiscoveries(
        ratio=1.0,
        target=np.array([[True], [False]]),
        entrapment=np.array([[True], [False]]),
        pairs=np.array([[0, 0], [1, 1]]),
        entrapment_over_target=np.array([[True], [False]]),
    )
    table = mean_fdp_intervals([panel], ONE_SET, SETTINGS)
    # Every replicate holds k copies of the discovered pair, so the lower bound is 0 or 50 %.
    # Resampling targets and shuffles separately would also give 33 % and 67 %.
    assert limits(table, "lower_bound") == (0.0, 50.0)
    assert limits(table, "paired") == (0.0, 150.0)


def test_foreign_panels_resample_targets_and_entrapments_separately() -> None:
    # Both targets are discovered, so every replicate keeps two target discoveries.
    panel = PanelDiscoveries(
        ratio=1.0,
        target=np.array([[True], [True]]),
        entrapment=np.array([[True], [False]]),
        pairs=None,
        entrapment_over_target=None,
    )
    table = mean_fdp_intervals([panel], ONE_SET, SETTINGS)
    # The lower bound is 0, 33 or 50 %; pooled resampling could drop both targets and reach 100 %.
    assert limits(table, "lower_bound") == (0.0, 50.0)
    assert set(table.estimator) == {"lower_bound", "combined"}


def test_one_draw_per_panel_covers_every_accepted_set() -> None:
    rng = np.random.default_rng(0)
    target, entrapment = rng.random((50, 1)) < 0.8, rng.random((50, 1)) < 0.1
    panel = PanelDiscoveries(1.0, np.hstack([target, target]), np.hstack([entrapment, entrapment]), None, None)
    table = mean_fdp_intervals([panel, panel], pd.DataFrame({"q_cut": [0.01, 0.02]}), SETTINGS)
    combined = table[table.estimator == "combined"]
    assert combined.lower.nunique() == combined.upper.nunique() == 1


def test_paired_and_unpaired_panels_are_not_averaged_together() -> None:
    paired = PanelDiscoveries(
        1.0, np.ones((1, 1), bool), np.ones((1, 1), bool), np.array([[0, 0]]), np.ones((1, 1), bool)
    )
    unpaired = paired._replace(pairs=None, entrapment_over_target=None)
    with pytest.raises(ValueError, match="paired or unpaired"):
        mean_fdp_intervals([paired, unpaired], ONE_SET, SETTINGS)


def test_pairs_outside_the_panel_fail_loudly() -> None:
    hits = pd.DataFrame({"peptide": ["AAAAAAAAAK"], "is_novel": [True], "is_entrap": [False], "PEP": [0.001]})
    with pytest.raises(ValueError, match="outside the panel"):
        panel_discoveries(
            [hits], {"AAAAAAAAAK"}, {"KAAAAAAAAA"}, [("CCCCCCCCCK", "KAAAAAAAAA")], "PEP", higher_is_better=False
        )
