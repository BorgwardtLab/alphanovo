"""Probability-filtered report membership, AlphaNovo crediting and scientific endpoints."""

import csv
import json

import pandas as pd
import pytest

from alphanovo.utils.io import json2dict
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import metaproteome_search_results as results
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

PARENT = "MPEPTIDEKPEPTIDEK"
AN = "a|alphanovo_1"
PSM_FIELDS = (
    "Spectrum",
    "Peptide",
    "Modified Peptide",
    "Charge",
    "Protein",
    "Mapped Proteins",
    "Probability",
    "Assigned Modifications",
    "Observed M/Z",
    "Retention",
)
PEPTIDE_FIELDS = ("Peptide", "Protein", "Mapped Proteins")
SEARCH_LABELS = {
    "pooled_standard": ("pooled", "pooled_standard", "standard"),
    "pooled_augmented": ("pooled", "pooled_augmented", "augmented"),
    "crossfit_A_standard": ("A", "baseline", "standard"),
    "crossfit_A_augmented": ("A", "heldout_augmented", "augmented"),
    "all12_A": ("A", "all_injection_discovery", "augmented"),
}
ION_FIELDS = ("Peptide Sequence", "Modified Sequence", "Charge", "Protein", "Mapped Proteins")


def _tsv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _psm(sequence="PEPTIDEK", scan=1, protein="reference", mapped="", modified="", charge=2, run="run"):
    return {
        "Spectrum": f"{run}.{scan:05}.{scan:05}.{charge}",
        "Peptide": sequence,
        "Modified Peptide": modified,
        "Charge": str(charge),
        "Protein": protein,
        "Mapped Proteins": mapped,
        "Assigned Modifications": "",
        "Probability": "0.99",
        "Observed M/Z": "464.7347",
        "Retention": "1200.25",
    }


def _peptide(sequence="PEPTIDEK", protein="reference", mapped=""):
    return {"Peptide": sequence, "Protein": protein, "Mapped Proteins": mapped}


def _ion(row):
    return {
        "Peptide Sequence": row["Peptide"],
        "Modified Sequence": row["Modified Peptide"],
        "Charge": row["Charge"],
        "Protein": row["Protein"],
        "Mapped Proteins": row["Mapped Proteins"],
    }


@pytest.fixture
def search_report(tmp_path):
    """Write FragPipe reports for one listed search, read them and return its two tables."""

    def build(name, psms, peptides=(), ions=()):
        reports = tmp_path / "searches" / name / "figure5"
        reports.mkdir(parents=True)
        for label, rows, fields in (("psm", psms, PSM_FIELDS), ("peptide", peptides, PEPTIDE_FIELDS)):
            _tsv(reports / f"{label}.tsv", fields, rows)
        _tsv(reports / "ion.tsv", ION_FIELDS, ions)
        config = tmp_path / f"{name}.yaml"
        write_json(config, {"paths": {"output_dir": str(reports.parent)}})
        prepared = tmp_path / "PREPARED.json"
        searches = json2dict(prepared)["searches"] if prepared.exists() else []
        fold, condition, search = SEARCH_LABELS[name]
        row = {"name": name, "config": str(config), "fold": fold, "condition": condition, "search": search}
        prepared.write_text(json.dumps({"searches": [*searches, row]}))
        output = tmp_path / "reporting" / "searches" / name
        results.prepare_search(tmp_path, name, output)
        return pd.read_parquet(output / "accepted.parquet"), pd.read_parquet(output / "peptide_report.parquet")

    return build


def test_heldout_searches_require_peptide_and_ion_report_membership(search_report):
    psms = [
        _psm("PEPTIDEK", 1),
        _psm("PEPTLDEK", 2),
        _psm("PEPTIDEK", 3, charge=3),
        _psm("PEPTIDEK", 4, modified="PEP[+1]TIDEK"),
    ]
    accepted, _ = search_report("crossfit_A_standard", psms, [_peptide("PEPTIDEK")], [_ion(psms[0]), _ion(psms[1])])
    assert accepted.scan.tolist() == [1]
    assert accepted.normalized_sequence.tolist() == ["PEPTIDEK"]
    assert accepted.iloc[0].retention == 1200.25
    assert accepted.iloc[0][["fold", "condition", "search"]].tolist() == ["A", "baseline", "standard"]


@pytest.mark.parametrize(
    "name", ["pooled_standard", "pooled_augmented", "crossfit_A_standard", "crossfit_A_augmented", "all12_A"]
)
def test_reported_psm_probability_is_inclusive_and_alphanovo_credit_needs_no_reference(search_report, name):
    psms = [
        _psm("PEPTIDEK", 1 + owner * 4 + position, protein=protein) | {"Probability": probability}
        for owner, protein in enumerate(("reference", AN))
        for position, probability in enumerate(("0.989999", "0.99", "0.990001", "1"))
    ]
    psms.extend(
        [
            _psm("PEPTIDEK", 9, protein="rev_reference") | {"Probability": "1"},
            _psm("PEPTIDEK", 10, protein="rev_reference", mapped=AN),
            _psm("PEPTIDEK", 11, protein=AN, mapped="a|alphanovo_2, rev_reference"),
            _psm("PEPTIDEK", 12, protein=AN, mapped="reference"),
            _psm("PEPTIDEK", 13, protein=""),
        ]
    )
    accepted, report = search_report(name, psms, [_peptide()], [_ion(psms[0])])
    assert accepted.scan.tolist() == [2, 3, 4, 6, 7, 8, 10, 11, 12]
    flags = accepted.set_index("scan")[["reference_assignment", "appended_assignment"]]
    assert flags.reference_assignment.tolist() == [True, True, True, False, False, False, False, False, True]
    assert (flags.appended_assignment == ~flags.reference_assignment).all()
    assert json.loads(accepted.set_index("scan").loc[11, "protein_ids"]) == [AN, "a|alphanovo_2"]
    assert report.sequence.tolist() == ["PEPTIDEK"]


@pytest.mark.parametrize(
    ("probabilities", "kept_charge"), [(("0.995", "0.999"), 3), (("0.999", "0.995"), 2), (("0.995", "0.995"), 2)]
)
def test_each_scan_keeps_its_highest_probability_charge(search_report, probabilities, kept_charge):
    psms = [
        _psm("PEPTIDEK", 1, charge=2) | {"Probability": probabilities[0]},
        _psm("PEPTLDEK", 1, charge=3, protein=AN) | {"Probability": probabilities[1]},
        _psm("PEPTIDEK", 1, charge=4, protein="rev_reference") | {"Probability": "1"},
        _psm("ACDEFGK", 2),
    ]
    peptides = [_peptide("PEPTIDEK"), _peptide("PEPTLDEK", AN), _peptide("ACDEFGK")]
    accepted, report = search_report("pooled_augmented", psms, peptides)
    assert set(report.sequence) == set(accepted.sequence)
    accepted = accepted.set_index("scan")
    assert accepted.charge.to_dict() == {1: kept_charge, 2: 2}
    assert accepted.loc[1, "observation_id"] == "pooled_augmented:run:1"
    assert bool(accepted.loc[1, "appended_assignment"]) is (kept_charge == 3)


def test_peptide_report_requires_qualifying_psm_support(search_report):
    psm = _psm(PARENT, 1, protein=AN) | {"Probability": "0.98"}
    accepted, report = search_report("pooled_augmented", [psm], [_peptide(PARENT, AN)], [_ion(psm)])
    assert accepted.empty
    assert report.empty


def test_heldout_yields_give_reference_precedence_within_each_search():
    columns = ["fold", "condition", "normalized_sequence", *results.SOURCE_FLAGS]
    rows = [
        ["A", "baseline", "AGGQK", True, False],
        ["A", "heldout_augmented", "ANQK", False, True],
        ["A", "heldout_augmented", "ANQK", True, False],
        ["A", "heldout_augmented", "AGGQK", False, True],
        ["A", "all_injection_discovery", "AGGQK", False, True],
        ["A", "all_injection_discovery", "ANQK", False, True],
        ["B", "heldout_augmented", "ANQK", False, True],
        ["C", "heldout_augmented", "ACDK", False, True],
        ["C", "all_injection_discovery", "ACDK", False, True],
        ["C", "all_injection_discovery", "AGGQK", False, True],
    ]
    yields = {row["fold"]: row for row in results.heldout_yields(pd.DataFrame(rows, columns=columns))}
    assert (yields["A"]["heldout_an_only_peptides"], yields["A"]["all12_an_only_peptides"]) == (1, 2)
    assert yields["A"]["yield_percent"] == 50
    assert yields["B"]["yield_percent"] is None
    assert yields["C"]["yield_percent"] == 50


def test_reference_reproducibility_counts_shared_unique_peptides_per_fold(search_report):
    accepted, _ = search_report(
        "pooled_standard",
        [
            _psm("PEPTIDEK", run="first"),
            _psm("PEPTIDEK", run="second"),
            _psm("AGGQK", 2, run="second"),
            _psm("PEPTLDEK", run="third"),
        ],
    )
    folds = {
        "A": {"heldout": ["first", "second"], "discovery": ["third"]},
        "B": {"heldout": ["third"], "discovery": ["first", "second"]},
    }
    assert results.reference_reproducibility(accepted, folds) == [
        {
            "fold": "A",
            "heldout_reference_peptides": 2,
            "discovery_reference_peptides": 1,
            "shared_reference_peptides": 1,
            "reproducibility_percent": 50,
        },
        {
            "fold": "B",
            "heldout_reference_peptides": 1,
            "discovery_reference_peptides": 2,
            "shared_reference_peptides": 1,
            "reproducibility_percent": 100,
        },
    ]
    folds["B"]["discovery"].append("absent")
    with pytest.raises(ValueError, match=r"Fold B.*absent"):
        results.reference_reproducibility(accepted, folds)


def test_pooled_endpoints_count_psms_and_alphanovo_only_peptides(search_report):
    standard = search_report("pooled_standard", [_psm()], [_peptide("PEPTIDEK"), _peptide("ANQK")])
    augmented = search_report(
        "pooled_augmented",
        [
            _psm(PARENT, 1, mapped=AN),
            _psm(PARENT, 2, protein=AN),
            _psm("PEPTIDEK", 3, mapped=AN),
            _psm("SNWK", 4),
            _psm("SGGWK", 5, protein=AN),
        ],
        [_peptide(PARENT, AN), _peptide("PEPTIDEK"), _peptide("AGGQK"), _peptide("SNWK"), _peptide("SGGWK", AN)],
    )
    tables = dict(zip(results.POOLED_SEARCHES, (standard, augmented), strict=True))
    endpoints = results.pooled_endpoints(
        {search: accepted for search, (accepted, _) in tables.items()},
        {search: report for search, (_, report) in tables.items()},
    )
    minus, plus = results.POOLED_SEARCHES
    assert endpoints["psm"][plus] == {"reference": 3, "appended": 2, "total": 5}
    assert endpoints["peptides"] == {
        plus: {"reference": 2, "appended_only": 2, "total": 4},
        minus: {"reference": 1, "appended_only": 0, "total": 1},
    }
    assert normalize_peptide_sequence(PARENT) in set(augmented[0].normalized_sequence)
