"""HLA length products retain PSM denominators and unique-backbone recovery."""

import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_1 import length_recall as hla1
from experiments.immunopeptidomics.hla_2 import length_recall as hla2
from experiments.immunopeptidomics.shared import novor


@pytest.fixture
def scored_psms(prepared_hla_entries):
    frame = pd.DataFrame(
        {
            "pep_gt": ["ACDEFGHK", "ACDEFGHK", "MPEPTLDE", "MPEPTLDE", "AAAAAAAAA", "AAAAAAAAAAAAA"],
            "nAA": [8, 8, 8, 8, 9, 13],
            "emitted": [True, True, True, False, True, True],
            "score": [0.9, 0.8, 0.7, float("nan"), 0.6, 0.5],
            "is_correct": [True, True, False, False, False, True],
            "valid": [True, True, True, False, True, True],
            "mass_valid": [True, True, True, False, True, True],
            "aa_matches": [8, 8, 0, 0, 0, 13],
            "aa_target": [8, 8, 8, 8, 9, 13],
            "aa_predicted": [8, 8, 8, 0, 9, 13],
        }
    )
    return prepared_hla_entries(frame.assign(rawbase="run", scan=range(len(frame))))


@pytest.mark.parametrize("bins", [hla1.LENGTH_BINS, hla2.LENGTH_BINS], ids=["hla1", "hla2"])
def test_novor_recovery_deduplicates_references_without_dropping_psm_errors(scored_psms, bins):
    counts, recovery, metrics = novor.summarize_lengths({"model": scored_psms}, bins)
    row = recovery.loc["model"]
    assert row["gt_peptides"] == (3 if bins is hla1.LENGTH_BINS else 4)
    assert row["correctly_assigned_unique_peptides"] == (1 if bins is hla1.LENGTH_BINS else 2)
    if bins is hla1.LENGTH_BINS:
        length = metrics["model"].set_index("nAA").loc[8]
        assert counts.to_dict() == {8: 4, 9: 1, 10: 0, 11: 0}
        assert length["novor_recall"] == pytest.approx(2 / 4)
        assert length["novor_precision"] == pytest.approx(2 / 3)
    else:
        length = metrics["model"].set_index("len_bin").loc["<=12"]
        assert counts.to_dict() == {"<=12": 5, "13-15": 1}
        assert length["novor_recall"] == pytest.approx(2 / 5)
        assert length["novor_precision"] == pytest.approx(2 / 4)


@pytest.mark.parametrize("bins", [hla1.LENGTH_BINS, hla2.LENGTH_BINS], ids=["hla1", "hla2"])
def test_novor_length_precision_retains_no_emission_convention(scored_psms, bins):
    missing = scored_psms.assign(
        emitted=False, mass_valid=False, valid=False, is_correct=False, aa_matches=0, aa_predicted=0
    )
    _, recovery, metrics = novor.summarize_lengths({"model": missing}, bins)
    populated = metrics["model"].loc[metrics["model"]["n_labeled"].gt(0)]
    assert populated["novor_recall"].tolist() == [0.0] * len(populated)
    assert populated["novor_precision"].tolist() == [1.0] * len(populated)
    assert recovery.loc["model", "reference_backbone_recall"] == 0.0
