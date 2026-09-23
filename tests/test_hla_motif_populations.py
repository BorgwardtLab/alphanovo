"""Regression coverage for mass-equivalent motifs and retained spectrum populations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2
from experiments.immunopeptidomics.shared import logo, motifs


def test_mirror_statistic_and_heights_are_il_representation_invariant() -> None:
    search = ["L" * 9] * 8 + ["A" * 9] * 2
    same = [peptide.replace("L", "I") for peptide in search]
    opposing = ["L" * 9] * 2 + ["A" * 9] * 8
    figures = []
    try:
        results = []
        for prediction, display_l in ((same, False), (same, True), (opposing, True)):
            fig, ax = plt.subplots()
            figures.append(fig)
            results.append(logo.draw_mirror_logo(ax, search, prediction, isoleucine_as_leucine=display_l))
        assert results[0]["similarity"] == pytest.approx(1.0)
        assert results[1]["similarity"] == pytest.approx(results[0]["similarity"])
        assert results[2]["similarity"] < results[0]["similarity"]
        first, frequencies, _ = logo._aligned_sequences_to_heights(search, 9)
        second, _, _ = logo._aligned_sequences_to_heights(same, 9)
        np.testing.assert_allclose(first, second)
        np.testing.assert_allclose(frequencies.sum(axis=1), 1.0)
        assert np.all(frequencies[:, motifs.AA_TO_IDX["L"]] == 0)
        np.testing.assert_allclose(frequencies[:, motifs.AA_TO_IDX["I"]], 0.8)
    finally:
        for fig in figures:
            plt.close(fig)


def test_class_one_counts_missing_input_outputs_and_length_without_shrinking_search() -> None:
    allele = "A*01:01"
    labels = pd.DataFrame(
        {
            "rawbase": ["run"] * 7,
            "scan": list(range(1, 8)),
            "sample": ["sample"] * 7,
            "peptide_unmod": ["AAAAAAAAA"] * 6 + ["AAAAAAAA"],
            "pep_gt": ["AAAAAAAAA"] * 6 + ["AAAAAAAA"],
            "nAA": [9] * 6 + [8],
        }
    )
    predictions = pd.DataFrame(
        {
            "rawbase": ["run"] * 4,
            "scan": [1, 2, 3, 4],
            "pep_pred": ["LLLLLLLLL", "LLLLLLLL", "", ""],
            "emitted": [True, True, True, False],
            "valid": [True, True, False, False],
        }
    )
    binders = pd.DataFrame({"allele": [allele, allele], "peptide": ["AAAAAAAAA", "AAAAAAAA"]})
    inputs = labels.loc[labels["scan"] != 6, ["rawbase", "scan"]]
    population = hla1.mirror_population(
        labels, predictions, binders, allele, {"sample": [allele]}, input_spectra=inputs
    )
    assert len(population.search) == 6
    assert population.paired_search == ["AAAAAAAAA"]
    assert population.paired_prediction == ["LLLLLLLLL"]
    counts = population.counts
    assert counts["n_reference"] == 7
    assert counts["n_search_wrong_length"] == 1
    for reason in ("missing_input", "missing_prediction", "abstained", "invalid_prediction", "prediction_wrong_length"):
        assert counts[f"n_{reason}"] == 1
    assert counts["n_eligible"] == counts["n_paired"] + sum(
        counts[f"n_{reason}"]
        for reason in (
            "missing_input",
            "missing_prediction",
            "abstained",
            "invalid_prediction",
            "prediction_wrong_length",
        )
    )
    unverified = hla1.mirror_population(labels, predictions, binders, allele, {"sample": [allele]})
    assert unverified.counts["n_missing_input"] is None
    assert unverified.counts["n_missing_prediction"] == 2


def test_class_two_counts_predictor_conditioning_and_pairs_by_spectrum() -> None:
    allele = "DRB1*01:01"
    search = "QLLLLLLLLLRR"
    labels = pd.DataFrame(
        {
            "rawbase": ["run"] * 5,
            "scan": [1, 2, 3, 4, 5],
            "sample": ["sample"] * 5,
            "dr": [allele] * 5,
            "peptide_unmod": [search] * 4 + ["AAAAAAAAAAA"],
        }
    )
    predictions = pd.DataFrame(
        {
            "rawbase": ["run"] * 4,
            "scan": [1, 2, 3, 4],
            "pep_pred": ["QIIIIIIIIIRR", "ACDEFGHIK", "CCCCCCCCC", "QQAAAAAAAARR"],
        }
    )
    cores = pd.DataFrame(
        [
            {"allele": allele, "set": "GT", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
            {"allele": allele, "set": "GT", "peptide": "AAAAAAAAAAA", "core": "A" * 9, "rank_el": 20.0},
            {"allele": allele, "set": "alphanovo", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
            {"allele": allele, "set": "alphanovo", "peptide": "CCCCCCCCC", "core": "C" * 9, "rank_el": 20.0},
            {"allele": allele, "set": "alphanovo", "peptide": "QQAAAAAAAARR", "core": "D" * 9, "rank_el": 1.0},
        ]
    )
    lookups = hla2._build_core_lookups(cores, [allele])
    population = hla2.mirror_population(labels, predictions, lookups, allele)
    assert len(population.search) == 4
    assert population.paired_search == population.paired_prediction == ["--QIIIIIIIIIRR-"]
    assert population.counts["n_search_nonbinder"] == 1
    assert population.counts["n_prediction_nonbinder"] == 1
    assert population.counts["n_prediction_missing_core"] == 1
    assert population.counts["n_prediction_unalignable_core"] == 1
    assert population.counts["n_eligible"] == 4
    assert population.counts["n_paired"] == 1


def test_class_two_counts_unsupported_predictor_inputs_as_unscored() -> None:
    allele = "DRB1*01:01"
    search = "QLLLLLLLLLRR"
    unsupported = "ACDEFGHIU"
    labels = pd.DataFrame(
        {
            "rawbase": ["run", "run"],
            "scan": [1, 2],
            "sample": ["sample", "sample"],
            "dr": [allele, allele],
            "peptide_unmod": [search, unsupported],
        }
    )
    predictions = pd.DataFrame({"rawbase": ["run"], "scan": [1], "pep_pred": [search]})
    cores = pd.DataFrame(
        [
            {"allele": allele, "set": "GT", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
            {"allele": allele, "set": "GT", "peptide": unsupported, "core": pd.NA, "rank_el": np.nan},
            {"allele": allele, "set": "alphanovo", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
        ]
    )

    population = hla2.mirror_population(labels, predictions, hla2._build_core_lookups(cores, [allele]), allele)

    assert population.counts["n_search_unscored"] == 1
    assert population.counts["n_search_nonbinder"] == 0
    assert population.counts["n_search_missing_core"] == 0
    assert population.counts["n_eligible"] == 1
    assert population.counts["n_paired"] == 1


def test_mirror_logo_only_warns_when_input_coverage_is_missing() -> None:
    sequences = ["PEPTIDEAA"]
    figures = []
    try:
        for missing in (0, 2, None):
            fig, ax = plt.subplots()
            figures.append(fig)
            logo.draw_mirror_logo(
                ax,
                sequences,
                sequences,
                population_counts={"n_eligible": 3, "n_missing_input": missing},
            )
        assert all(text.get_gid() != "mirror-input-coverage" for text in figures[0].axes[0].texts)
        assert [text.get_text() for text in figures[1].axes[0].texts if text.get_gid() == "mirror-input-coverage"] == [
            "missing input: 2"
        ]
        assert [text.get_text() for text in figures[2].axes[0].texts if text.get_gid() == "mirror-input-coverage"] == [
            "input coverage unverified"
        ]
    finally:
        for fig in figures:
            plt.close(fig)


def test_empty_paired_motif_has_no_estimable_similarity_but_preserves_denominator() -> None:
    fig, ax = plt.subplots()
    try:
        stats = logo.draw_mirror_logo(ax, [], [], population_counts={"n_eligible": 10, "n_missing_input": None})
        assert np.isnan(stats["similarity"])
        assert stats["retention_up"] == stats["retention_down"] == 0
    finally:
        plt.close(fig)
