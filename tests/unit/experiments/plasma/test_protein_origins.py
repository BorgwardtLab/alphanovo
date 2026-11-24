import pandas as pd
import pytest

from experiments.plasma.protein_origins import (
    BiologicalProteinIds,
    classify_biological_protein_ids,
    split_entrapment_observations,
)

TARGET = "a|alphanovo_1"
CONTROL = "a|entrap_pooled_PEPTIDE"
REFERENCE = "sp|P02768|ALBU_HUMAN"
CRAP = "crap|P00761"
CONTAMINANT = "cont_P02769"


@pytest.mark.parametrize(
    ("value", "targets", "contaminants", "reference", "missing"),
    [
        (REFERENCE, set(), set(), {REFERENCE}, False),
        (f"{CRAP};{CONTAMINANT.upper()}", set(), {CRAP, CONTAMINANT.upper()}, set(), False),
        (TARGET, {TARGET}, set(), set(), False),
        (CONTROL, set(), set(), set(), False),
        (f"{TARGET.upper()};{CONTROL.upper()}", {TARGET.upper()}, set(), set(), False),
        (f" {TARGET};{CONTROL};{REFERENCE}; ", {TARGET}, set(), {REFERENCE}, False),
        ("", set(), set(), set(), True),
        (None, set(), set(), set(), True),
    ],
)
def test_classify_biological_protein_ids(value, targets, contaminants, reference, missing):
    assert classify_biological_protein_ids(value) == BiologicalProteinIds(targets, contaminants, reference, missing)


def test_split_entrapment_observations():
    frame = pd.DataFrame(
        {"Protein.Ids": [CONTROL, f"{CONTROL};{REFERENCE}", CONTAMINANT, "", None]}, index=[8, 5, 3, 6, 9]
    )
    biological, controls = split_entrapment_observations(frame)
    assert biological.index.tolist() == [5, 3, 6, 9]
    assert controls.index.tolist() == [8]
