"""Reference-backbone recovery and genotype-conditioned motif populations."""

import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror
from experiments.immunopeptidomics.shared import denovo_spectra, search_recovery


def test_recovery_counts_rejects_different_search_peptide_sets() -> None:
    first = pd.DataFrame([{"pep_gt": "AAAA", "novor_match": True}])
    second = pd.DataFrame([{"pep_gt": "BBBB", "novor_match": True}])

    with pytest.raises(ValueError, match="search-peptide denominator"):
        search_recovery.recovery_counts({"first": first, "second": second})


def test_recovery_counts_orders_models_over_one_shared_search_set() -> None:
    first = pd.DataFrame(
        [
            {"pep_gt": "AAAA", "pep_pred": "AAAA", "novor_match": True},
            {"pep_gt": "BBBB", "pep_pred": "BBBB", "novor_match": True},
            {"pep_gt": "CCCC", "pep_pred": "CCCC", "novor_match": False},
        ]
    )
    second = first.assign(novor_match=[True, False, False])

    counts = search_recovery.recovery_counts({"first": first, "second": second})

    assert counts.index.tolist() == ["second", "first"]
    assert counts["gt_peptides"].tolist() == [3, 3]
    assert counts["correctly_assigned_unique_peptides"].tolist() == [1, 2]
    assert counts["reference_backbone_recall"].tolist() == pytest.approx([1 / 3, 2 / 3])


def test_full_search_truth_vetoes_heldout_scans_and_peptides_from_excluded_runs(prepared_hla_entries) -> None:
    full_labels = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 1, "pep_gt": "AAAA", "sample": "s1"},
            {"rawbase": "run", "scan": 2, "pep_gt": "BBBB", "sample": "s1"},
            {"rawbase": "excluded", "scan": 1, "pep_gt": "KNOWN", "sample": "s2"},
        ]
    )
    predictions = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 1, "pep_pred": "CCCC", "score": 0.99},
            {"rawbase": "run", "scan": 3, "pep_pred": "EEEE", "score": 0.95},
            {"rawbase": "run", "scan": 4, "pep_pred": "AAAA", "score": 0.96},
            {"rawbase": "run", "scan": 5, "pep_pred": "GG<UNK>", "score": 0.97},
            {"rawbase": "run", "scan": 6, "pep_pred": "HHHHH", "score": 0.98},
            {"rawbase": "run", "scan": 7, "pep_pred": "KNOWN", "score": 0.99},
            {"rawbase": "unsearched", "scan": 1, "pep_pred": "IIII", "score": 0.99},
        ]
    )
    full_labels = prepared_hla_entries(full_labels)
    predictions = prepared_hla_entries(predictions)
    shared_predictions = predictions[predictions["rawbase"] == "run"]

    novel = denovo_spectra.novel_on_unidentified(shared_predictions, full_labels, length_range=(4, 4))

    assert novel[["rawbase", "scan", "pep_pred"]].to_dict("records") == [
        {"rawbase": "run", "scan": 3, "pep_pred": "EEEE"}
    ]


def test_hla2_motif_power_and_psms_are_restricted_to_allele_carriers(prepared_hla_entries) -> None:
    allele_a, allele_b = "DRB1*01:01", "DRB1*02:01"
    search_a = f"Q{'A' * 9}RR"
    search_b = f"DDD{'E' * 9}FFF"
    prediction_a = f"SSS{'C' * 9}TTT"
    gt_rows = [{"rawbase": "a", "scan": 1, "sample": "sa", "dr": allele_a, "peptide_unmod": search_a}]
    gt_rows.extend(
        {"rawbase": "b", "scan": scan, "sample": "sb", "dr": allele_b, "peptide_unmod": "SHARED"}
        for scan in range(1, 6)
    )
    gt_rows.extend(
        {"rawbase": "c", "scan": scan, "sample": "sb", "dr": allele_b, "peptide_unmod": search_b}
        for scan in range(1, 4)
    )
    gt = prepared_hla_entries(pd.DataFrame(gt_rows))
    predictions = gt.assign(pep_pred=prediction_a)
    cores = pd.DataFrame(
        [
            {"allele": allele_a, "set": "GT", "peptide": search_a, "core": "A" * 9, "rank_el": 1.0},
            {"allele": allele_b, "set": "GT", "peptide": search_b, "core": "E" * 9, "rank_el": 1.0},
            {"allele": allele_a, "set": "AlphaNovo", "peptide": prediction_a, "core": "C" * 9, "rank_el": 1.0},
        ]
    )

    assert make_pxd6939_hla2_motif_mirror.top_powered_alleles(gt, cores, count=3) == [allele_b, allele_a]
    with pytest.raises(ValueError, match="count must be positive"):
        make_pxd6939_hla2_motif_mirror.top_powered_alleles(gt, cores, count=0)
    core_lookups = make_pxd6939_hla2_motif_mirror._build_core_lookups(cores, [allele_a])
    up, down = make_pxd6939_hla2_motif_mirror.mirror_sequences(gt, predictions, core_lookups, allele_a)
    assert up == [f"--Q{'A' * 9}RR-"]
    assert down == [prediction_a]


def test_hla1_summary_mirrors_select_one_powered_allele_per_locus(
    monkeypatch: pytest.MonkeyPatch,
    prepared_hla_entries,
) -> None:
    allele_counts = {
        "A*01:01": 2,
        "A*02:01": 1,
        "B*07:02": 2,
        "B*08:01": 2,
        "C*03:04": 1,
        "C*04:01": 3,
    }
    peptides = {allele: f"{amino_acid * 9}" for allele, amino_acid in zip(allele_counts, "ACDEFG", strict=True)}
    labels = []
    predictions = []
    binders = []
    genotypes = {}
    scan = 0
    for allele, count in allele_counts.items():
        sample = f"sample-{allele}"
        genotypes[sample] = [allele]
        peptide = peptides[allele]
        binders.append({"allele": allele, "peptide": peptide})
        for _ in range(count):
            scan += 1
            labels.append(
                {
                    "rawbase": "run",
                    "scan": scan,
                    "sample": sample,
                    "peptide_unmod": peptide,
                    "pep_gt": peptide,
                    "nAA": 9,
                }
            )
            predictions.append({"rawbase": "run", "scan": scan, "pep_pred": "LLLLLLLLL"})

    monkeypatch.setattr(
        make_pxd6939_hla1_motif_mirror,
        "load_inputs",
        lambda _gt: (
            prepared_hla_entries(pd.DataFrame(labels)),
            prepared_hla_entries(pd.DataFrame(predictions)),
            pd.DataFrame(binders),
            genotypes,
        ),
    )
    mirrors = make_pxd6939_hla1_motif_mirror.top_locus_mirrors("ground-truth")

    assert {locus: mirror[0] for locus, mirror in mirrors.items()} == {
        "A": "A*01:01",
        "B": "B*07:02",
        "C": "C*04:01",
    }
    assert mirrors["A"][1:] == (["AAAAAAAAA", "AAAAAAAAA"], ["LLLLLLLLL", "LLLLLLLLL"])


def test_reference_backbone_recovery_requires_correct_spectrum_chemistry():
    swapped = pd.DataFrame(
        {
            "pep_gt": ["ACDEFGHK", "LMNPQRST"],
            "pep_pred": ["LMNPQRST", "ACDEFGHK"],
            "novor_match": [False, False],
        }
    )
    counts = search_recovery.recovery_counts({"swapped": swapped}).loc["swapped"]
    assert counts["gt_peptides"] == 2
    assert counts["correctly_assigned_unique_peptides"] == 0
    assert counts["reference_backbone_recall"] == 0
