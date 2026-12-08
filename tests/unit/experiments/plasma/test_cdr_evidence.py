import pandas as pd
import pytest

from experiments.plasma.figures.plot_cdr_evidence import displayed_fragments


@pytest.fixture
def fragments():
    return pd.DataFrame(
        {
            "fragment": ["y3(+1)", "y4(+1)", "b7(+1)", "y5(+1)", "b2(+1)"],
            "apex_ppm": [-1.2, 5.0, -20.0, 2.5, 0.3],
            "observed_intensity": [0.2, 1.0, 0.9, 0.5, 0.7],
            "predicted_intensity": [0.25, 1.0, 0.02, 0.4, 0.0],
        }
    )


def test_fragment_outside_the_mass_error_limit_is_neither_displayed_nor_correlated(fragments):
    kept, pearson = displayed_fragments(fragments, mass_error_ppm_max=5.0)

    assert kept.fragment.tolist() == ["y3(+1)", "y4(+1)", "y5(+1)", "b2(+1)"]
    predicted = fragments.iloc[[0, 1, 3]]
    assert pearson == pytest.approx(predicted.observed_intensity.corr(predicted.predicted_intensity))
