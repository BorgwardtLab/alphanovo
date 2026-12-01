"""Regression coverage for mass-equivalent motifs and retained spectrum populations."""

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.immunopeptidomics.hla_1 import motif_mirror as hla1
from experiments.immunopeptidomics.hla_2 import motif_mirror as hla2


@pytest.mark.parametrize("identity", ["gt", "alphanovo", "unknown"])
def test_class_two_rejects_noncanonical_binding_sets(identity: str) -> None:
    cores = pd.DataFrame(
        [{"allele": "DRB1*01:01", "set": identity, "peptide": "A" * 9, "core": "A" * 9, "rank_el": 1.0}]
    )
    labels = pd.DataFrame({"sample": ["sample"], "dr": ["DRB1*01:01"], "sequence": ["A" * 9]})
    with pytest.raises(ValueError, match="canonical model identities"):
        hla2.top_powered_alleles(labels, cores)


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
            "sequence": ["AAAAAAAAA"] * 6 + ["AAAAAAAA"],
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
    assert counts["n_eligible"] == 6
    assert counts["n_paired"] == 1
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
            "sequence": [search] * 4 + ["AAAAAAAAAAA"],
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
            {"allele": allele, "set": "GT", "peptide": search.replace("L", "I"), "core": "I" * 9, "rank_el": 20.0},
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
            "sequence": [search, unsupported],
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


@pytest.mark.parametrize("kind", ["hla1", "hla2"])
def test_motif_loaders_pair_prepared_entries_with_configured_predictions(
    kind, prepared_hla_entries, tmp_path, monkeypatch
):
    allele = "A*01:01" if kind == "hla1" else "DRB1*01:01"
    peptide = "ACDEFGHLK"
    labels = prepared_hla_entries(
        pd.DataFrame({"rawbase": ["run"], "scan": [1], "sample": ["sample"], "sequence": [peptide]})
    )
    labels["hla" if kind == "hla1" else "dr"] = allele
    gt = tmp_path / "references.parquet"
    labels.to_parquet(gt)
    predictions_path = tmp_path / "predictions.parquet"
    predictions = labels[ENTRY_KEYS].assign(
        pep_pred=peptide, score=1.0, valid=True, emitted=True, pred_masses=[[1.0] * 9]
    )
    predictions.to_parquet(predictions_path)
    bindings_path = tmp_path / "binders.parquet"
    module = hla1 if kind == "hla1" else hla2
    monkeypatch.setitem(module.BENCHMARKS[f"{kind}_pxd6939"].pred_dirs, "AlphaNovo", str(predictions_path))
    if kind == "hla1":
        pd.DataFrame({"allele": [allele], "peptide": [peptide]}).to_parquet(bindings_path)
        monkeypatch.setattr(hla1, "GT_ALLELE_BINDERS", str(bindings_path))
        reference, outputs, binders, genotypes = hla1.load_inputs(str(gt))
        population = hla1.mirror_population(reference, outputs, binders, allele, genotypes, input_spectra=labels)
    else:
        pd.DataFrame(
            {"allele": allele, "set": ["GT", "AlphaNovo"], "peptide": peptide, "core": peptide, "rank_el": 1.0}
        ).to_parquet(bindings_path)
        monkeypatch.setattr(hla2, "CORES", str(bindings_path))
        population = hla2.top_allele_populations(str(gt), input_spectra=labels)[allele]
    assert population.counts["n_missing_input"] == 0
    assert population.counts["n_paired"] == 1
    assert population.paired_search == population.paired_prediction
