from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.plasma.panels.plasma_literature_panels import (
    CONFIRMATION_FIELDS,
    DONORS,
    N_COVERAGE_POINTS,
    ORIGIN_STRATA,
    ORIGIN_STRATUM_BY_SOURCE,
    PREPARATIONS,
    _confirmation_curve,
    _draw_confirmation_curve,
    _draw_origin_rarefaction,
    _draw_preparation_complementarity,
    _load_confirmation_candidates,
    _origin_rarefaction,
    _preparation_complementarity,
    _restrict_sample_sets_to_origins,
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


def test_origin_population_excludes_accepted_peptides_below_the_analysis_floor() -> None:
    sample_sets, origins = _origin_inputs()
    first = next(iter(sample_sets))
    sample_sets[first] = frozenset({*sample_sets[first], "outside_origin_population"})

    restricted = _restrict_sample_sets_to_origins(sample_sets, origins, Path("origins.tsv"))

    assert "outside_origin_population" not in set().union(*restricted.values())
    assert set().union(*restricted.values()) == set(origins["peptide"])


def test_origin_population_rejects_origin_peptides_absent_from_dia() -> None:
    sample_sets, origins = _origin_inputs()
    missing = "shared_0"
    sample_sets = {key: frozenset(peptides - {missing}) for key, peptides in sample_sets.items()}

    with pytest.raises(ValueError, match="origin peptides are absent from the accepted DIA union"):
        _restrict_sample_sets_to_origins(sample_sets, origins, Path("origins.tsv"))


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


def test_literature_panels_expose_their_measurement_scales() -> None:
    confirmation = _confirmation_curve(_confirmation_rows(), n_bootstraps=20, seed=7)
    sample_sets, origins = _origin_inputs()
    rarefaction = _origin_rarefaction(sample_sets, origins, n_permutations=20, seed=7)
    complementarity = _preparation_complementarity(sample_sets, origins)
    figures = [
        _draw_confirmation_curve(confirmation),
        _draw_origin_rarefaction(rarefaction),
        _draw_preparation_complementarity(complementarity),
    ]
    try:
        assert figures[0].axes[0].get_xlim() == pytest.approx((0, 100))
        assert figures[1].axes[0].get_yscale() == "log"
        assert figures[2].axes[0].get_ylim()[1] == pytest.approx(110)
    finally:
        for figure in figures:
            plt.close(figure)
