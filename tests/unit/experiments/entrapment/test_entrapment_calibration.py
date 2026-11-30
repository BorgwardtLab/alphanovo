import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from experiments.entrapment.calibration import calibration_tile, format_limit


@pytest.fixture
def sweep() -> pd.DataFrame:
    rows = []
    for target, scale in (("E_coli", 1.0), ("G_gallus", 3.0)):
        for level in (0.005, 0.01, 0.02):
            rows.append(
                {
                    "target": target,
                    "arm": "shuffled",
                    "evidence_filter": "none",
                    "fdr_level": level,
                    "lower_bound": 50 * level * scale,
                    "combined": 100 * level * scale,
                    "paired": 75 * level * scale,
                }
            )
            rows.append({**rows[-1], "arm": "foreign", "combined": 999.0})
    return pd.DataFrame(rows)


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_tile_annotates_mean_estimates_at_the_working_level_in_legend_order(ax, sweep) -> None:
    calibration_tile(ax, sweep, "shuffled", ["lower_bound", "combined", "paired"], "none", "fdr_level")
    assert [text.get_text() for text in ax.texts] == ["2.00% at 1%", "1.50% at 1%", "1.00% at 1%"]


def test_tile_annotates_the_student_t_interval_over_targets(ax, sweep) -> None:
    calibration_tile(ax, sweep, "shuffled", ["combined"], "none", "fdr_level", confidence_level=0.95)
    assert [text.get_text() for text in ax.texts] == ["2.00% (\N{MINUS SIGN}10.71 to 14.71%) at 1%"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.396, "0.40"), (-0.014, "\N{MINUS SIGN}0.01"), (-0.004, "0.00")],
)
def test_interval_limits_use_a_minus_sign_unless_they_round_to_zero(value, expected) -> None:
    assert format_limit(value, ".2f") == expected


def test_tile_draws_the_diagonal_the_working_point_and_one_mean_curve_per_estimator(ax, sweep) -> None:
    calibration_tile(ax, sweep, "shuffled", ["combined", "paired"], "none", "fdr_level")
    assert list(ax.lines[2].get_xdata()) == [0.5, 1.0, 2.0]
    assert list(ax.lines[2].get_ydata()) == [1.0, 2.0, 4.0]
    assert list(ax.lines[3].get_ydata()) == [0.75, 1.5, 3.0]
