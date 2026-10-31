"""Reference-backbone recovery and genotype-conditioned motif populations."""

import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror
from experiments.immunopeptidomics.shared import search_recovery


def test_recovery_counts_rejects_different_search_peptide_sets() -> None:
    first = pd.DataFrame([{"pep_gt": "AAAA", "is_correct": True}])
    second = pd.DataFrame([{"pep_gt": "BBBB", "is_correct": True}])

    with pytest.raises(ValueError, match="search-peptide denominator"):
        search_recovery.recovery_counts({"first": first, "second": second})


def test_recovery_counts_orders_models_over_one_shared_search_set() -> None:
    first = pd.DataFrame(
        [
            {"pep_gt": "AAAA", "pep_pred": "AAAA", "is_correct": True},
            {"pep_gt": "BBBB", "pep_pred": "BBBB", "is_correct": True},
            {"pep_gt": "CCCC", "pep_pred": "CCCC", "is_correct": False},
        ]
    )
    second = first.assign(is_correct=[True, False, False])

    counts = search_recovery.recovery_counts({"first": first, "second": second})

    assert counts.index.tolist() == ["second", "first"]
    assert counts["gt_peptides"].tolist() == [3, 3]
    assert counts["correctly_assigned_unique_peptides"].tolist() == [1, 2]
    assert counts["reference_backbone_recall"].tolist() == pytest.approx([1 / 3, 2 / 3])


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
    population = make_pxd6939_hla2_motif_mirror.mirror_population(gt, predictions, core_lookups, allele_a)
    assert population.search == [f"--Q{'A' * 9}RR-"]
    assert population.prediction == [prediction_a]


@pytest.fixture
def hla1_motif_inputs(prepared_hla_entries):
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

    return (
        prepared_hla_entries(pd.DataFrame(labels)),
        prepared_hla_entries(pd.DataFrame(predictions)),
        pd.DataFrame(binders),
        genotypes,
    )


@pytest.mark.parametrize(
    ("locus", "allele_expected", "sequence_expected", "psms_expected"),
    [("A", "A*01:01", "A" * 9, 2), ("B", "B*07:02", "D" * 9, 2), ("C", "C*04:01", "G" * 9, 3)],
)
def test_hla1_motifs_select_one_powered_allele_per_locus(
    hla1_motif_inputs, locus, allele_expected, sequence_expected, psms_expected
):
    labels, predictions, binders, genotypes = hla1_motif_inputs
    available = sorted(allele for allele in binders.allele if allele.startswith(f"{locus}*"))
    allele = make_pxd6939_hla1_motif_mirror.best_powered_allele(labels, binders, genotypes, available)
    assert allele == allele_expected
    population = make_pxd6939_hla1_motif_mirror.mirror_population(labels, predictions, binders, allele, genotypes)
    assert population.search == [sequence_expected] * psms_expected
    assert population.prediction == ["LLLLLLLLL"] * psms_expected


def test_reference_backbone_recovery_requires_correct_spectrum_chemistry():
    swapped = pd.DataFrame(
        {
            "pep_gt": ["ACDEFGHK", "LMNPQRST"],
            "pep_pred": ["LMNPQRST", "ACDEFGHK"],
            "is_correct": [False, False],
        }
    )
    counts = search_recovery.recovery_counts({"swapped": swapped}).loc["swapped"]
    assert counts["gt_peptides"] == 2
    assert counts["correctly_assigned_unique_peptides"] == 0
    assert counts["reference_backbone_recall"] == 0
