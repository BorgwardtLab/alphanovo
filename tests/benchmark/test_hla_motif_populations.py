"""Regression coverage for mass-equivalent motifs and retained spectrum populations."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2


@pytest.mark.parametrize("identity", ["gt", "alphanovo", "unknown"])
def test_class_two_rejects_noncanonical_binding_sets(identity: str) -> None:
    cores = pd.DataFrame(
        [{"allele": "DRB1*01:01", "set": identity, "peptide": "A" * 9, "core": "A" * 9, "rank_el": 1.0}]
    )
    with pytest.raises(ValueError, match="canonical model identities"):
        hla2._build_core_lookups(cores, ["DRB1*01:01"])


@pytest.mark.parametrize("repeated_acquisition", [False, True])
def test_class_one_counts_missing_input_outputs_and_length_without_shrinking_search(
    prepared_hla_entries, repeated_acquisition
) -> None:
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
    labels, predictions = prepared_hla_entries(labels), prepared_hla_entries(predictions)
    if repeated_acquisition:
        labels.loc[1, ["scan", "source_spectrum_id"]] = [1, "1"]
        predictions.loc[1, ["scan", "source_spectrum_id"]] = [1, "1"]
    binders = pd.DataFrame({"allele": [allele, allele], "peptide": ["AAAAAAAAA", "AAAAAAAA"]})
    inputs = labels.loc[labels["scan"] != 6]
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


def test_class_two_counts_predictor_conditioning_and_pairs_by_entry(prepared_hla_entries) -> None:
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
            {"allele": allele, "set": "AlphaNovo", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
            {"allele": allele, "set": "AlphaNovo", "peptide": "CCCCCCCCC", "core": "C" * 9, "rank_el": 20.0},
            {"allele": allele, "set": "AlphaNovo", "peptide": "QQAAAAAAAARR", "core": "D" * 9, "rank_el": 1.0},
        ]
    )
    labels, predictions = prepared_hla_entries(labels), prepared_hla_entries(predictions)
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


def test_class_two_counts_unsupported_predictor_inputs_as_unscored(prepared_hla_entries) -> None:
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
            {"allele": allele, "set": "AlphaNovo", "peptide": search, "core": "L" * 9, "rank_el": 1.0},
        ]
    )

    labels, predictions = prepared_hla_entries(labels), prepared_hla_entries(predictions)
    population = hla2.mirror_population(labels, predictions, hla2._build_core_lookups(cores, [allele]), allele)

    assert population.counts["n_search_unscored"] == 1
    assert population.counts["n_search_nonbinder"] == 0
    assert population.counts["n_search_missing_core"] == 0
    assert population.counts["n_eligible"] == 1
    assert population.counts["n_paired"] == 1


@pytest.mark.parametrize(("module", "benchmark_name"), [(hla1, "hla1_pxd6939"), (hla2, "hla2_pxd6939")])
def test_standalone_motif_command_uses_configured_inference_population(
    module, benchmark_name, prepared_hla_entries, tmp_path, monkeypatch
):
    allele = "A*01:01" if module is hla1 else "DRB1*01:01"
    peptide = "ACDEFGHIK"
    labels = prepared_hla_entries(
        pd.DataFrame(
            {
                "rawbase": ["run"],
                "scan": [1],
                "sample": ["sample"],
                "dr": [allele],
                "peptide_unmod": [peptide],
                "pep_gt": [peptide],
                "nAA": [9],
            }
        )
    )
    predictions = prepared_hla_entries(
        pd.DataFrame(
            {
                "rawbase": ["run"],
                "scan": [1],
                "pep_pred": [peptide],
                "emitted": [True],
                "valid": [True],
            }
        )
    )
    ground_truth = tmp_path / "labels.parquet"
    inputs_path = tmp_path / "inputs.parquet"
    labels.to_parquet(ground_truth, index=False)
    labels.to_parquet(inputs_path, index=False)
    benchmark = replace(
        module.BENCHMARKS[benchmark_name],
        gt=str(ground_truth),
        input_spectra_paths={model: str(inputs_path) for model in module.BENCHMARKS[benchmark_name].pred_dirs},
    )
    monkeypatch.setitem(module.BENCHMARKS, benchmark_name, benchmark)
    monkeypatch.setattr(module, "cohort_labels", lambda *_args: labels)
    if module is hla1:
        bindings = pd.DataFrame({"allele": [allele], "peptide": [peptide]})
        loaded = (labels, predictions, bindings, {"sample": [allele]})
    else:
        cores = pd.DataFrame(
            {
                "allele": [allele, allele],
                "set": ["GT", "AlphaNovo"],
                "peptide": [peptide, peptide],
                "core": [peptide, peptide],
                "rank_el": [1.0, 1.0],
            }
        )
        loaded = (labels, predictions, cores)
    monkeypatch.setattr(module, "load_inputs", lambda *_args, **_kwargs: loaded)
    rendered = {}
    monkeypatch.setattr(module, "_save_motif_atlas", lambda populations, *_args: rendered.update(populations))
    result = CliRunner().invoke(module.app, ["--alleles", allele, "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    assert rendered[allele].counts["n_missing_input"] == 0
    assert rendered[allele].counts["n_paired"] == 1
