import json

import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from alphanovo.utils.dia_report import DIAReportPolicy
from experiments.plasma.figures import prepare_search_yield
from experiments.plasma.figures.prepare_pep_distribution import load_canonical_hits
from experiments.plasma.ig_annotation import match_and_number_airr


@pytest.fixture
def shuffled_report(tmp_path):
    rows = []
    for donor in match_and_number_airr.DONORS:
        for sequence, proteins, charge in (
            ("ACDEFGHIK", "alphanovo_1; ENTRAP_2", 2),
            ("ACDEFGHIK", "alphanovo_1", 3),
            ("LMNPQRSTV", "ENTRAP_3; P12345", 2),
            ("DEFGHIKLM", "ENTRAP_4", 2),
        ):
            rows.append(
                {
                    "Run": f"plasma_{donor}_A1",
                    "Precursor.Id": sequence + str(charge),
                    "Stripped.Sequence": sequence,
                    "Protein.Ids": proteins,
                    "Q.Value": 0.001,
                    "PEP": 0.002,
                }
            )
    report = tmp_path / "expanded_shuffled" / "report.parquet"
    report.parent.mkdir()
    pd.DataFrame(rows).to_parquet(report, index=False)
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=9)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"acceptance_policy": policy.to_dict()}))
    pd.DataFrame(
        {"workflow": "uniprot", "peptide": ["ACDEFGHIK", "LMNPQRSTV"], "provenance": ["airr", "canonical"]}
    ).to_csv(tmp_path / "peptide_provenance.tsv", sep="\t", index=False)
    return report, manifest, policy


@pytest.fixture
def search_yield_inputs(shuffled_report, tmp_path):
    extended, manifest, _policy = shuffled_report
    observations = pd.read_parquet(extended).assign(Decoy=0)
    reference = tmp_path / "historical_baseline" / "baseline.parquet"
    reference.parent.mkdir()
    observations.loc[observations["Stripped.Sequence"].eq("LMNPQRSTV")].assign(**{"Protein.Ids": "P12345"}).to_parquet(
        reference, index=False
    )
    shared_row = observations.index[observations["Stripped.Sequence"].eq("LMNPQRSTV")][0]
    observations.loc[shared_row, "Protein.Ids"] = "alphanovo_2"
    rejected = [
        {**observations.iloc[0], **changes}
        for changes in ({"Q.Value": 0.02}, {"PEP": 0.02}, {"Stripped.Sequence": "SHORT"}, {"Decoy": 1})
    ]
    pd.concat([observations, pd.DataFrame(rejected)], ignore_index=True).to_parquet(extended, index=False)
    return reference, extended, manifest, tmp_path / "search_yield"


@pytest.mark.parametrize("consumer", ["search_yield", "pep_distribution", "airr_observations"])
def test_figure_inputs_exclude_only_control_observations_and_retain_precursors(shuffled_report, consumer):
    report, manifest, policy = shuffled_report
    if consumer == "search_yield":
        accepted = prepare_search_yield._load_accepted_identifications(report, policy)
    elif consumer == "pep_distribution":
        accepted, _, _ = load_canonical_hits(report, manifest)
    else:
        observations, accepted = match_and_number_airr._observations(
            {"report_path": str(report), "acceptance_policy": policy.to_dict()}, {"ACDEFGHIK", "LMNPQRSTV"}
        )
        assert len(observations) == 36
    assert len(accepted) == 54
    assert accepted["Stripped.Sequence"].value_counts().to_dict() == {"ACDEFGHIK": 36, "LMNPQRSTV": 18}
    assert prepare_search_yield._alpha_novo_only(accepted["Protein.Ids"]).sum() == 36


def test_search_yield_accepts_separate_reports_and_preserves_counting_units(search_yield_inputs):
    reference, extended, manifest, output = search_yield_inputs
    app = typer.Typer()
    app.command()(prepare_search_yield.main)
    result = CliRunner().invoke(
        app,
        [
            "--reference-report",
            str(reference),
            "--extended-report",
            str(extended),
            "--project",
            "LabCohort_Neat",
            "--cascade-manifest",
            str(manifest),
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    counts = pd.read_csv(output / "search_yield_counts.tsv", sep="\t").set_index("search_space")
    assert counts[["reference_or_shared", "alpha_novo_only", "total"]].to_dict("index") == {
        "Reference": {"reference_or_shared": 1, "alpha_novo_only": 0, "total": 1},
        "+ AlphaNovo": {"reference_or_shared": 1, "alpha_novo_only": 1, "total": 2},
    }
    assert counts[["raw_report_hits", "raw_accepted_hits", "accepted_alpha_novo_only_hits"]].to_dict("index") == {
        "Reference": {"raw_report_hits": 18, "raw_accepted_hits": 18, "accepted_alpha_novo_only_hits": 0},
        "+ AlphaNovo": {"raw_report_hits": 76, "raw_accepted_hits": 54, "accepted_alpha_novo_only_hits": 37},
    }
    assignments = pd.read_csv(output / "peptide_search_assignments.tsv", sep="\t")
    assert assignments.to_dict("records") == [
        {"peptide": "ACDEFGHIK", "alpha_novo_only": True, "workflow": "uniprot"},
        {"peptide": "LMNPQRSTV", "alpha_novo_only": False, "workflow": "uniprot"},
    ]
    receipt = json.loads((output / "search_yield_manifest.json").read_text())
    assert [report["path"] for report in receipt["reports"]] == [str(reference), str(extended)]
    assert receipt["canonical_peptide_count"] == 2


@pytest.mark.parametrize("mismatch", ["policy", "universe"])
def test_search_yield_requires_canonical_policy_and_matching_extended_universe(search_yield_inputs, mismatch):
    reference, extended, manifest, output = search_yield_inputs
    if mismatch == "policy":
        cascade = json.loads(manifest.read_text())
        cascade["acceptance_policy"]["pep_value_max"] = None
        manifest.write_text(json.dumps(cascade))
        message = "Require canonical"
    else:
        provenance = manifest.parent / "peptide_provenance.tsv"
        pd.read_csv(provenance, sep="\t").iloc[:1].to_csv(provenance, sep="\t", index=False)
        message = "differ from the canonical universe"
    with pytest.raises(ValueError, match=message):
        prepare_search_yield.prepare(reference, extended, "LabCohort_Neat", output, manifest)
    assert not output.exists()
