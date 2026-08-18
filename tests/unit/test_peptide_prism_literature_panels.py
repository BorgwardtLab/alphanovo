from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.peptide_prism import plasma_literature_panels
from experiments.peptide_prism.plasma_literature_panels import (
    CONFIRMATION_FIELDS,
    DONORS,
    N_COVERAGE_POINTS,
    NULL_TYPES,
    ORIGIN_STRATA,
    ORIGIN_STRATUM_BY_SOURCE,
    PREPARATIONS,
    ConfirmationCurve,
    RarefactionCurve,
    _confirmation_curve,
    _draw_confirmation_curve,
    _draw_null_models,
    _draw_origin_rarefaction,
    _draw_preparation_complementarity,
    _load_confirmation_candidates,
    _load_null_models,
    _origin_rarefaction,
    _preparation_complementarity,
)


def test_origin_strata_name_every_sharing_value_they_accept() -> None:
    assert set(ORIGIN_STRATUM_BY_SOURCE.values()) == set(ORIGIN_STRATA)
    assert ("CDS", "private") not in ORIGIN_STRATUM_BY_SOURCE
    assert {sharing for origin, sharing in ORIGIN_STRATUM_BY_SOURCE if origin == "CDS_variant"} == {
        "public",
        "private",
    }


def _confirmation_rows() -> pd.DataFrame:
    rows = []
    for donor in DONORS:
        for score, confirmed, neat, spec in (
            (0.99, True, True, False),
            (0.97, True, False, True),
            (0.95, False, False, False),
            (0.91, False, False, False),
        ):
            rows.append(
                {
                    "donor": donor,
                    "peptide": f"{donor}_{score}",
                    "prediction_score_max": score,
                    "bagged": False,
                    "appended_to_extended_fasta": True,
                    "confirmed": confirmed,
                    "confirmed_neat": neat,
                    "confirmed_spec": spec,
                }
            )
    return pd.DataFrame(rows)


def _origin_inputs() -> tuple[dict[tuple[str, str], frozenset[str]], pd.DataFrame]:
    sample_sets: dict[tuple[str, str], frozenset[str]] = {}
    rows = []
    for stratum_index, stratum in enumerate(ORIGIN_STRATA):
        shared = f"shared_{stratum_index}"
        origin, sharing = {
            "Reference CDS": ("CDS", "shared_reference"),
            "IG public": ("IG", "public"),
            "IG private": ("IG", "private"),
            "CDS variant": ("CDS_variant", "private"),
            "Unassigned": ("unassigned", "none"),
        }[stratum]
        rows.append({"peptide": shared, "origin": origin, "sharing": sharing, "stratum": stratum})
        for donor_index, _donor in enumerate(DONORS):
            for preparation in PREPARATIONS:
                peptide = f"{preparation}_{stratum_index}_{donor_index}"
                rows.append({"peptide": peptide, "origin": origin, "sharing": sharing, "stratum": stratum})
    origins = pd.DataFrame(rows).drop_duplicates("peptide", ignore_index=True)

    for donor_index, donor in enumerate(DONORS):
        for preparation in PREPARATIONS:
            peptides = {f"shared_{stratum_index}" for stratum_index in range(len(ORIGIN_STRATA))}
            peptides.update(
                f"{preparation}_{stratum_index}_{donor_index}" for stratum_index in range(len(ORIGIN_STRATA))
            )
            sample_sets[(donor, preparation)] = frozenset(peptides)
    return sample_sets, origins


@pytest.fixture
def null_results(tmp_path: Path) -> Path:
    null_dir = tmp_path / "13_matching_null_len9"
    null_dir.mkdir()
    pd.DataFrame(
        [
            {"null_type": null_type, "draw": draw, "count": count}
            for null_type, counts in (("decoy", (0, 1, 0, 1)), ("repertoire", (2, 3, 4, 3)))
            for draw, count in enumerate(counts)
        ]
    ).to_csv(null_dir / "null_draws.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {
                "null_type": "decoy",
                "n_shuffles": 4,
                "observed": 10,
                "null_mean": 0.5,
                "empirical_fdr": 0.05,
                "null_sd": 0.58,
                "null_min": 0,
                "null_max": 1,
                "p_value": 0.2,
            },
            {
                "null_type": "repertoire",
                "n_shuffles": 4,
                "observed": 10,
                "null_mean": 3.0,
                "empirical_fdr": 0.3,
                "null_sd": 0.82,
                "null_min": 2,
                "null_max": 4,
                "p_value": 0.2,
            },
        ]
    ).to_csv(null_dir / "null_summary.tsv", sep="\t", index=False)
    return tmp_path


def test_confirmation_loader_keeps_only_appended_candidates(tmp_path: Path) -> None:
    for donor in DONORS:
        directory = tmp_path / donor
        directory.mkdir()
        pd.DataFrame(
            [
                {
                    "donor": donor,
                    "peptide": f"{donor}_kept",
                    "prediction_score_max": 0.99,
                    "bagged": False,
                    "appended_to_extended_fasta": True,
                    "confirmed": True,
                    "confirmed_neat": True,
                    "confirmed_spec": False,
                },
                {
                    "donor": donor,
                    "peptide": f"{donor}_untested",
                    "prediction_score_max": 0.98,
                    "bagged": False,
                    "appended_to_extended_fasta": False,
                    "confirmed": False,
                    "confirmed_neat": False,
                    "confirmed_spec": False,
                },
            ]
        ).to_csv(directory / "peptide_confirmations.tsv", sep="\t", index=False)

    candidates = _load_confirmation_candidates(tmp_path)

    assert len(candidates) == len(DONORS)
    assert candidates["appended_to_extended_fasta"].all()
    assert set(candidates["donor"]) == set(DONORS)

    first_path = tmp_path / DONORS[0] / "peptide_confirmations.tsv"
    inconsistent = pd.read_csv(first_path, sep="\t")
    inconsistent.loc[0, "confirmed"] = False
    inconsistent.to_csv(first_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="confirmed must equal"):
        _load_confirmation_candidates(tmp_path)


def test_score_curve_is_donor_macro_and_uses_independent_confirmation() -> None:
    curve = _confirmation_curve(_confirmation_rows(), n_bootstraps=20, seed=3)
    half_coverage = 49

    assert len(curve.coverage) == N_COVERAGE_POINTS
    assert curve.coverage[half_coverage] == pytest.approx(0.5)
    assert curve.rates["confirmed"][half_coverage] == pytest.approx(1.0)
    assert curve.rates["confirmed"][-1] == pytest.approx(0.5)
    assert curve.rates["confirmed_neat"][-1] == pytest.approx(0.25)
    assert curve.rates["confirmed_spec"][-1] == pytest.approx(0.25)
    assert curve.base_rate == pytest.approx(0.5)
    assert np.all(curve.lower <= curve.rates["confirmed"])
    assert np.all(curve.upper >= curve.rates["confirmed"])


def test_score_curve_breaks_exact_score_ties_independently_of_input_order() -> None:
    candidates = _confirmation_rows()
    candidates["prediction_score_max"] = 0.95

    ordered = _confirmation_curve(candidates, n_bootstraps=20, seed=3)
    shuffled = _confirmation_curve(candidates.sample(frac=1, random_state=4), n_bootstraps=20, seed=3)

    for field in CONFIRMATION_FIELDS:
        assert ordered.rates[field] == pytest.approx(shuffled.rates[field])
    assert ordered.lower == pytest.approx(shuffled.lower)
    assert ordered.upper == pytest.approx(shuffled.upper)


def test_origin_rarefaction_randomizes_donors_without_changing_terminal_richness() -> None:
    sample_sets, origins = _origin_inputs()
    curve = _origin_rarefaction(sample_sets, origins, n_permutations=20, seed=5)

    for stratum in ORIGIN_STRATA:
        assert curve.terminal[stratum] == 37
        assert curve.median[stratum][0] == pytest.approx(3)
        assert curve.marginal_at_end[stratum] == pytest.approx(2)
        assert np.all(np.diff(curve.median[stratum]) >= 0)


def test_preparation_complementarity_partitions_each_donor_origin_union() -> None:
    sample_sets, origins = _origin_inputs()
    table = _preparation_complementarity(sample_sets, origins)

    fraction_columns = [f"{category}_fraction" for category in ("neat_only", "both", "spec_only")]
    assert len(table) == len(DONORS) * len(ORIGIN_STRATA)
    assert (table["union"] == 3).all()
    assert (table[["neat_only", "both", "spec_only"]].sum(axis=1) == table["union"]).all()
    assert table[fraction_columns].to_numpy() == pytest.approx(1 / 3)


def test_null_loader_preserves_both_full_candidate_controls(null_results: Path) -> None:
    draws, summary = _load_null_models(null_results)

    assert tuple(summary["null_type"]) == NULL_TYPES
    assert draws.groupby("null_type", observed=False).size().tolist() == [4, 4]
    assert summary.set_index("null_type").loc["repertoire", "empirical_fdr"] == pytest.approx(0.3)


def test_null_loader_rejects_duplicate_draw_ids(null_results: Path) -> None:
    path = null_results / "13_matching_null_len9" / "null_draws.tsv"
    draws = pd.read_csv(path, sep="\t")
    draws.loc[(draws["null_type"] == "decoy") & (draws["draw"] == 3), "draw"] = 2
    draws.to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="draws 0 through 3 once"):
        _load_null_models(null_results)


@pytest.mark.parametrize("field", ["null_mean", "null_sd", "empirical_fdr", "p_value"])
def test_null_loader_rejects_summary_values_not_supported_by_draws(null_results: Path, field: str) -> None:
    path = null_results / "13_matching_null_len9" / "null_summary.tsv"
    summary = pd.read_csv(path, sep="\t")
    summary.loc[summary["null_type"] == "decoy", field] = 99
    summary.to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match=f"{field} does not match"):
        _load_null_models(null_results)


def test_literature_panels_expose_their_measurement_scales(null_results: Path) -> None:
    confirmation = _confirmation_curve(_confirmation_rows(), n_bootstraps=20, seed=7)
    sample_sets, origins = _origin_inputs()
    rarefaction = _origin_rarefaction(sample_sets, origins, n_permutations=20, seed=7)
    complementarity = _preparation_complementarity(sample_sets, origins)
    null_draws, null_summary = _load_null_models(null_results)
    figures = [
        _draw_confirmation_curve(confirmation),
        _draw_origin_rarefaction(rarefaction),
        _draw_preparation_complementarity(complementarity),
        _draw_null_models(null_draws, null_summary),
    ]
    try:
        assert figures[0].axes[0].get_xlim() == pytest.approx((0, 100))
        assert figures[1].axes[0].get_yscale() == "log"
        assert figures[2].axes[0].get_ylim()[1] == pytest.approx(110)
        assert [tick.get_text() for tick in figures[3].axes[0].get_yticklabels()] == [
            "Peptide scramble",
            "Repertoire scramble",
        ]
    finally:
        for figure in figures:
            plt.close(figure)


def test_run_emits_only_the_four_literature_panels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = _confirmation_rows()
    sample_sets, origins = _origin_inputs()
    confirmation = ConfirmationCurve(
        coverage=np.array([1.0]),
        rates={field: np.array([0.5]) for field in CONFIRMATION_FIELDS},
        lower=np.array([0.4]),
        upper=np.array([0.6]),
        base_rate=0.5,
        n_candidates=len(candidates),
    )
    rarefaction = RarefactionCurve(
        donors=np.arange(1, len(DONORS) + 1),
        median={stratum: np.ones(len(DONORS)) for stratum in ORIGIN_STRATA},
        lower={stratum: np.ones(len(DONORS)) for stratum in ORIGIN_STRATA},
        upper={stratum: np.ones(len(DONORS)) for stratum in ORIGIN_STRATA},
        terminal=dict.fromkeys(ORIGIN_STRATA, 1),
        marginal_at_end=dict.fromkeys(ORIGIN_STRATA, 0.0),
        n_permutations=1,
    )
    null_draws = pd.DataFrame({"null_type": ["decoy", "repertoire"], "draw": [0, 0], "count": [0, 1]})
    null_summary = pd.DataFrame(
        {
            "null_type": ["decoy", "repertoire"],
            "n_shuffles": [1, 1],
            "observed": [2, 2],
            "null_mean": [0.0, 1.0],
            "empirical_fdr": [0.0, 0.5],
        }
    )
    panel = object()

    monkeypatch.setattr(plasma_literature_panels, "_load_confirmation_candidates", lambda _root: candidates)
    monkeypatch.setattr(plasma_literature_panels, "_confirmation_curve", lambda *_args, **_kwargs: confirmation)
    monkeypatch.setattr(plasma_literature_panels, "_load_origin_inputs", lambda _root: (sample_sets, origins))
    monkeypatch.setattr(plasma_literature_panels, "_origin_rarefaction", lambda *_args, **_kwargs: rarefaction)
    monkeypatch.setattr(
        plasma_literature_panels, "_preparation_complementarity", lambda *_args, **_kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(plasma_literature_panels, "_load_null_models", lambda _root: (null_draws, null_summary))
    monkeypatch.setattr(plasma_literature_panels, "_draw_confirmation_curve", lambda _curve: panel)
    monkeypatch.setattr(plasma_literature_panels, "_draw_origin_rarefaction", lambda _curve: panel)
    monkeypatch.setattr(plasma_literature_panels, "_draw_preparation_complementarity", lambda _table: panel)
    monkeypatch.setattr(plasma_literature_panels, "_draw_null_models", lambda _draws, _summary: panel)
    emitted: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        plasma_literature_panels,
        "save_panel",
        lambda _panel, _out_dir, stem, *, formats: emitted.append((stem, formats)),
    )

    plasma_literature_panels.run(tmp_path, tmp_path, tmp_path, 1, 1)

    assert emitted == [
        ("plasma_alphanovo_confirmation_curve", plasma_literature_panels.PANEL_FORMATS),
        ("plasma_origin_rarefaction", plasma_literature_panels.PANEL_FORMATS),
        ("plasma_origin_prep_complementarity", plasma_literature_panels.PANEL_FORMATS),
        ("plasma_bcr_null_model_comparison", plasma_literature_panels.PANEL_FORMATS),
    ]
