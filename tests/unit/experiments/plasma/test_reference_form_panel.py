"""Reference-form panel of the plasma shuffled entrapment and its part of the search yield."""

import pandas as pd
import pytest

from alphanovo.utils.dia_report import DIAReportPolicy
from experiments.entrapment.intact import reference_form_pairs, reference_form_targets
from experiments.plasma.dia_search import shuffled_entrapment as controls
from experiments.plasma.figures import prepare_search_yield

POLICY = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=7)
TARGET, CONTROL = "NPEPTIDEK", "EPNTPIDEK"
DEAMIDATED = ((1, "Deamidated@N"),)
ALPHANOVO_TARGET, ALPHANOVO_CONTROL = "ACDEFGHIK", "GFCAEDHIK"
RECEIPT = {
    "complete": True,
    "T_A": [ALPHANOVO_TARGET],
    "E_A": [ALPHANOVO_CONTROL],
    "pairs": [[ALPHANOVO_TARGET, ALPHANOVO_CONTROL]],
}
ALPHANOVO_HIT = ("alphanovo_1", ALPHANOVO_TARGET, ALPHANOVO_TARGET)
REFERENCE_UNMODIFIED = ("P12345", TARGET, TARGET)
REFERENCE_DEAMIDATED = ("P12345", TARGET, "N(UniMod:7)PEPTIDEK")
CONTROL_UNMODIFIED = ("entrap_reference_form_1", CONTROL, CONTROL)
CONTROL_DEAMIDATED = ("entrap_reference_form_1", CONTROL, "EPN(UniMod:7)TPIDEK")


@pytest.fixture
def pairs() -> pd.DataFrame:
    return reference_form_pairs([(TARGET, CONTROL)], {TARGET: {(), DEAMIDATED}})


@pytest.fixture
def library_forms() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence": [TARGET, TARGET],
            "mods": ["", "Deamidated@N"],
            "mod_sites": ["", "1"],
            "in_digest": [True, False],
        }
    )


def _report(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Run": "run",
                "Protein.Ids": proteins,
                "Stripped.Sequence": stripped,
                "Modified.Sequence": modified,
                "PEP": 0.001,
                "Q.Value": 0.001,
                "Decoy": 0,
            }
            for proteins, stripped, modified in rows
        ]
    )


def test_reference_spellings_differing_by_il_share_one_target_within_the_length_bounds(tmp_path):
    path = tmp_path / "extended.reference_forms.tsv"
    pd.DataFrame(
        {"sequence": ["QAMSLLK", "QAMSIIK", "SHORTK"], "mods": ["", "Oxidation@M", ""], "mod_sites": ["", "3", ""]}
    ).to_csv(path, sep="\t", index=False)
    assert reference_form_targets(path, 7, 30) == {"QAMSIIK": {(), ((3, "Oxidation@M"),)}}


def test_reference_form_pairs_move_each_form_with_its_residue(pairs):
    assert pairs.to_dict("records") == [
        {
            "target_sequence": TARGET,
            "target_mods": "",
            "target_mod_sites": "",
            "control_sequence": CONTROL,
            "control_mods": "",
            "control_mod_sites": "",
        },
        {
            "target_sequence": TARGET,
            "target_mods": "Deamidated@N",
            "target_mod_sites": "1",
            "control_sequence": CONTROL,
            "control_mods": "Deamidated@N",
            "control_mod_sites": "3",
        },
    ]


@pytest.mark.parametrize(
    ("observed", "discoveries"),
    [
        (REFERENCE_UNMODIFIED, (0, 0)),
        (REFERENCE_DEAMIDATED, (1, 0)),
        (CONTROL_UNMODIFIED, (0, 0)),
        (CONTROL_DEAMIDATED, (0, 1)),
    ],
)
def test_reference_forms_count_only_the_forms_outside_the_digest(pairs, library_forms, observed, discoveries):
    summary = controls.summarize_report(_report(ALPHANOVO_HIT, observed), RECEIPT, POLICY, 30, pairs, library_forms)
    pooled = summary.loc[summary.panel.eq("reference_forms") & summary.scope.eq("pooled")].iloc[0]
    assert (pooled.database_targets, pooled.database_controls) == (1, 1)
    assert discoveries == (pooled.N_T, pooled.N_E)


def test_reference_form_hits_leave_the_alphanovo_rows_unchanged(pairs, library_forms):
    alone, beside = (
        controls.summarize_report(_report(ALPHANOVO_HIT, *rows), RECEIPT, POLICY, 30, pairs, library_forms)
        for rows in ((), (REFERENCE_DEAMIDATED, CONTROL_UNMODIFIED, CONTROL_DEAMIDATED))
    )
    pd.testing.assert_frame_equal(alone.loc[alone.panel.eq("alphanovo")], beside.loc[beside.panel.eq("alphanovo")])
    assert alone.loc[alone.panel.eq("alphanovo") & alone.scope.eq("pooled"), "N_T"].item() == 1


def test_search_yield_separates_peptides_seen_only_as_reference_forms(tmp_path):
    report = tmp_path / "report.parquet"
    _report(
        ALPHANOVO_HIT,
        REFERENCE_DEAMIDATED,
        ("P12345", "NQEPTIDEK", "NQEPTIDEK"),
        ("P12345", "NQEPTIDEK", "N(UniMod:7)QEPTIDEK"),
        CONTROL_DEAMIDATED,
    ).to_parquet(report)
    outside_digest = {"NPEPTIDEK|1:UniMod:7", "NQEPTIDEK|1:UniMod:7"}
    counts, peptides = prepare_search_yield._count_report(report, POLICY, outside_digest)
    assert {key: counts[key] for key in ("reference_or_shared", "reference_form_only", "alpha_novo_only")} == {
        "reference_or_shared": 1,
        "reference_form_only": 1,
        "alpha_novo_only": 1,
    }
    assert peptides.loc[TARGET].tolist() == [False, True]
