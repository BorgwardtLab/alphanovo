from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.cli import candidate_selection
from alphanovo.utils.data import PREDICTION_COLUMN_CALIBRATED_SCORE, PREDICTION_COLUMN_UNCALIBRATED_SCORE
from alphanovo.utils.fasta_mapping import parse_fasta


@pytest.mark.parametrize(
    ("scores", "predicted_error", "threshold"),
    [
        ([0.99, 0.97, 0.9], 0.05, 0.9),
        ([0.9, 0.99, 0.8, 0.97], 0.05, 0.9),
        ([1.0, 0.9, 0.9], 0.05, 0.9),
        ([1.0, 0.99], 0, 1.0),
        ([0.9], 0.05, float("inf")),
        ([], 0.05, float("inf")),
    ],
)
def test_calibrated_score_cutoff(scores, predicted_error, threshold):
    """Accept from the highest score down while the mean predicted error stays within the bound.

    The cutoff is inclusive, so predictions tied with the last accepted one are accepted with it.
    """
    assert candidate_selection._calibrated_score_cutoff(np.array(scores), predicted_error) == threshold


def run_candidate_selection(config, path) -> pd.DataFrame:
    """Save the configuration, run it and return the cutoff of every group."""
    OmegaConf.save(config, path)
    candidate_selection.main(path)
    return pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")


def read_labels(config) -> pd.DataFrame:
    return pd.read_csv(config.psm_reports[0], sep="\t", keep_default_na=False)


def write_labels(config, labels: pd.DataFrame) -> None:
    labels.to_csv(config.psm_reports[0], sep="\t", index=False)


def rewrite_predictions(config, acquisition: str, **columns) -> None:
    path = config.acquisitions[acquisition]
    pd.read_csv(path).assign(**columns).to_csv(path, index=False)


@pytest.fixture
def selection_config(tmp_path):
    """Write one prediction CSV per acquisition, with modified, wrong and missing labels.

    The uncalibrated scores rank opposite to the calibrated ones, so a cutoff read from them would differ.
    """
    report = tmp_path / "psm.tsv"
    acquisitions = {}
    for name, scores in {"run.a": [0.99] * 19 + [0.0], "run.b": [0.97, 0.9], "run.c": [1.0]}.items():
        frame = pd.DataFrame(
            {
                "spec_idx": range(1, len(scores) + 1),
                PREDICTION_COLUMN_CALIBRATED_SCORE: scores,
                PREDICTION_COLUMN_UNCALIBRATED_SCORE: [1 - score for score in scores],
            }
        )
        frame["prec_mz"] = 500.0 + frame.spec_idx
        frame["beam_rank"] = 0
        frame["peptide_prediction_detokenized_unmodified"] = "PEPTIDEM"
        frame["peptide_prediction_detokenized"] = "PEPTIDE[Oxidation@M]"
        frame["sequence_with_bags"] = "PEPTIDEM"
        if name == "run.a":
            frame = pd.concat([frame, frame.iloc[[0]].assign(beam_rank=1, **{PREDICTION_COLUMN_CALIBRATED_SCORE: 1.0})])
        acquisitions[name] = str(tmp_path / f"{name}.csv")
        frame.to_csv(acquisitions[name], index=False)
    rows = [("run.a", scan, "8M(15.9949)", 0.99, "rev_ref") for scan in range(1, 20)]
    rows += [rows[0], ("run.a", 20, "", 0.98, "ref"), ("run.b", 1, "", 0.99, "ref"), ("run.c", 1, "", 1, "rev_ref")]
    rows += [("run.c", 1, "8M(15.9949)", 0.99, "ref")]
    pd.DataFrame(
        [
            (
                f"{name}.{scan}.{scan}.2",
                "PEPTLDEM",
                mods,
                500.0 + scan,
                probability,
                protein,
                "ref" if name == "run.a" else "",
            )
            for name, scan, mods, probability, protein in rows
        ],
        columns=[
            "Spectrum",
            "Peptide",
            "Assigned Modifications",
            "Observed M/Z",
            "Probability",
            "Protein",
            "Mapped Proteins",
        ],
    ).to_csv(report, sep="\t", index=False)
    config = OmegaConf.create(
        {
            "paths": {"output_dir": str(tmp_path / "output")},
            "psm_reports": [str(report)],
            "acquisitions": acquisitions,
            "groups": {"a": ["run.a"], "b": ["run.b"], "c": ["run.c"]},
        }
    )
    return config, tmp_path / "candidate_selection.yaml"


@pytest.fixture
def selection_fasta_config(selection_config):
    """Add unlabelled peptides spanning cutoffs and the existing FASTA filters."""
    config, path = selection_config
    reference = path.with_name("reference.fasta")
    reference.write_text(">sp|REF|REFERENCE\nPEPTLDEMPPPPPPPPKACDEFGQK\n")
    candidates = pd.DataFrame(
        [
            ("run.a", 21, 0.9, "ACDEFGHIK"),
            ("run.a", 22, 0.9, "ACDEFGHLK"),
            ("run.a", 23, 0.1, "GGGGGGGGK"),
            ("run.a", 24, 0.9, "PPPPPPPPK"),
            ("run.a", 25, 0.9, "ACDEFGAGK"),
            ("run.a", 26, 0.8, "VVVVVVVVK"),
            ("run.a", 27, 0.9, "KLMNPQRST"),
            ("run.b", 3, 0.9, "FFFFFFFFK"),
            ("run.c", 2, 1.0, "TTTTTTTTK"),
        ],
        columns=[
            "raw_name",
            "spec_idx",
            PREDICTION_COLUMN_CALIBRATED_SCORE,
            "peptide_prediction_detokenized_unmodified",
        ],
    )
    candidates[PREDICTION_COLUMN_UNCALIBRATED_SCORE] = 0.5
    sequences = candidates.peptide_prediction_detokenized_unmodified
    candidates["peptide_prediction_detokenized"] = sequences
    candidates["sequence_with_bags"] = sequences.replace({"KLMNPQRST": "KLMN[PQ]RST"})
    candidates["beam_rank"] = 0
    candidates["prec_mz"] = 400.0
    for name, rows in candidates.groupby("raw_name"):
        predictions = config.acquisitions[name]
        pd.concat([pd.read_csv(predictions), rows.drop(columns="raw_name")]).to_csv(predictions, index=False)
    config.extend_fasta = {"reference_fastas": [str(reference)], "options": {}, "workers": 1}
    return config, path


@pytest.mark.parametrize(("filtering", "count"), [("pooled", 21), ("group", 20)])
@pytest.mark.parametrize("search", [False, True])
def test_selection_groups_and_search(selection_config, monkeypatch, filtering, count, search):
    """Apply pooled or group cutoffs, with or without a preceding search, and drop contradicted predictions."""
    config, path = selection_config
    config.filtering = filtering
    report = config.psm_reports[0]
    submit, worker = Mock(), Mock()
    monkeypatch.setattr(candidate_selection, "submit_stages", submit)
    monkeypatch.setattr(candidate_selection, "run_dda_search", worker)
    if search:
        search_path = path.with_name("search.yaml")
        OmegaConf.save(
            OmegaConf.create({"paths": {"output_dir": "search", "scratch_root": None}, "workflow": {}}), search_path
        )
        config.search = str(search_path)
        del config.psm_reports
        finder = Mock(return_value=[report])
        monkeypatch.setattr(candidate_selection, "find_psm_reports", finder)
    OmegaConf.save(config, path)
    candidate_selection.main(path)
    if search:
        submitted, steps, calls, _ = submit.call_args.args
        assert steps == (candidate_selection.DDASearchStep.SEARCH,)
        function, arguments = calls["search"]
        function(submitted, *arguments)
        worker.assert_called_once_with(submitted.search, scratch_root=None)
        finder.assert_called_once_with(Path("search"))
    else:
        submit.assert_not_called()
        worker.assert_not_called()
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    summary = pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")
    assert len(accepted) == count
    assert accepted.beam_rank.eq(0).all()
    assert set(accepted.raw_name) == ({"run.a", "run.b", "run.c"} if filtering == "pooled" else {"run.a", "run.c"})
    assert 1 not in set(accepted.spec_idx[accepted.raw_name == "run.b"])
    assert summary.threshold.tolist() == [0.9, 0.99, 0.97, 1.0]
    assert summary.labelled["pooled"] == summary.accepted_labelled["pooled"] == 21
    assert summary.accepted["pooled"] == 21
    assert (summary.accepted["pooled"] if filtering == "pooled" else summary.accepted.drop("pooled").sum()) == count
    assert summary.agreement["pooled"] == pytest.approx(20 / 21)


@pytest.mark.parametrize(
    ("filtering", "predicted_error", "full_coverage", "expected"),
    [
        ("pooled", 0.05, False, {"ACDEFGHIK", "VVVVVVVVK", "KIMNPQRST", "FFFFFFFFK", "TTTTTTTTK"}),
        ("group", 0.05, False, {"ACDEFGHIK", "VVVVVVVVK", "KIMNPQRST", "TTTTTTTTK"}),
        ("group", 0.05, True, {"ACDEFGHIK", "VVVVVVVVK", "TTTTTTTTK"}),
        ("pooled", 0, False, {"TTTTTTTTK"}),
    ],
)
def test_selection_extends_one_fasta(selection_fasta_config, filtering, predicted_error, full_coverage, expected):
    """Append the accepted union after reference matching, I/L deduplication and coverage filtering."""
    config, path = selection_fasta_config
    config.filtering = filtering
    config.predicted_error = predicted_error
    config.extend_fasta.options.require_full_coverage = full_coverage
    run_candidate_selection(config, path)
    reference = parse_fasta(config.extend_fasta.reference_fastas[0])
    extended = parse_fasta(f"{config.paths.output_dir}/extended.fasta")
    assert {header: extended[header] for header in reference} == reference
    appended = [sequence for header, sequence in extended.items() if header.startswith("a|alphanovo_")]
    assert len(appended) == len(expected)
    assert set(appended) == expected


@pytest.mark.parametrize(
    ("invalid_input", "message"),
    [
        ("label", "Conflicting labels for 1 scans"),
        ("appended", "reference-only search: run.b.1.1.2 maps to a|alphanovo_1"),
        ("precursor", "1 labelled scans differ from their prediction precursor"),
        ("same_site", "Several modifications on one residue"),
        ("group", "partition"),
        ("unknown_residue", "Unresolved reference residue sequence.*PEPTXDEM"),
        ("unknown_token", "tokens outside the alphabet: PEPTIDE\\[Unknown@M\\]"),
        ("calibrated_score", "1 top predictions in .*run.b.csv have no calibrated_score"),
        ("rejected_report", "No accepted labels for configured acquisitions"),
    ],
)
def test_invalid_labels_and_groups_fail(selection_config, invalid_input, message):
    """Reject ambiguous or unsupported labels, unknown prediction tokens and inconsistent groups."""
    config, path = selection_config
    labels = read_labels(config)
    if invalid_input == "group":
        config.groups.b.append("run.a")
    elif invalid_input == "unknown_token":
        rewrite_predictions(config, "run.b", peptide_prediction_detokenized="PEPTIDE[Unknown@M]")
    elif invalid_input == "calibrated_score":
        path_b = config.acquisitions["run.b"]
        predictions = pd.read_csv(path_b)
        predictions.loc[0, PREDICTION_COLUMN_CALIBRATED_SCORE] = np.nan
        predictions.to_csv(path_b, index=False)
    elif invalid_input in ("appended", "precursor", "same_site"):
        column, value = {
            "appended": ("Protein", "a|alphanovo_1"),
            "precursor": ("Observed M/Z", 502.0),
            "same_site": ("Assigned Modifications", "8M(15.9949), 8M(15.9949)"),
        }[invalid_input]
        labels.loc[labels.Spectrum == "run.b.1.1.2", column] = value
    elif invalid_input == "rejected_report":
        labels["Probability"] = 0.98
    elif invalid_input == "unknown_residue":
        labels["Peptide"] = "PEPTXDEM"
    else:
        labels = pd.concat([labels, labels.iloc[[0]].assign(Peptide="AAAAAAAM")])
    write_labels(config, labels)
    with pytest.raises(ValueError, match=message):
        run_candidate_selection(config, path)


@pytest.mark.parametrize(
    ("search_output", "keep_reports", "message"),
    [("search", True, "remove psm_reports"), (None, False, "output directories must differ")],
)
def test_search_settings_fail_before_submission(selection_config, monkeypatch, search_output, keep_reports, message):
    """Reject report paths the search writes itself, and a shared output directory, before submitting."""
    config, path = selection_config
    search_path = path.with_name("search.yaml")
    output = search_output or config.paths.output_dir
    OmegaConf.save(
        OmegaConf.create({"paths": {"output_dir": output, "scratch_root": None}, "workflow": {}}), search_path
    )
    config.search = str(search_path)
    if not keep_reports:
        del config.psm_reports
    submit = Mock()
    monkeypatch.setattr(candidate_selection, "submit_stages", submit)
    with pytest.raises(ValueError, match=message):
        run_candidate_selection(config, path)
    submit.assert_not_called()


def assert_run_b_agreement(config, path, *, agrees: bool) -> None:
    """Group b accepts its labelled scan only when the prediction agrees with the label, whose agreement it reports."""
    config.filtering = "group"
    summary = run_candidate_selection(config, path)
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    assert summary.threshold["b"] == 0.97
    assert summary.agreement["b"] == float(agrees)
    assert accepted.spec_idx[accepted.raw_name == "run.b"].tolist() == ([1] if agrees else [])
    assert "label_sequence" not in accepted.columns


@pytest.mark.parametrize(
    ("assigned", "prediction", "bags", "agrees"),
    [
        ("", "EPPTIDEM", "[EP]PTIDEM", True),
        ("", "EPPTIDEM", "EPPTIDEM", False),
        ("", "PEPTDIEM", "[EP]PTDIEM", False),
        ("N-term(42.0106)", "[Acetyl@Any_N-term]EPPTIDEM", "[EP]PTIDEM", True),
        ("C-term(-0.9840)", "EPPTIDEM[Amidated@Any_C-term]", "[EP]PTIDEM", True),
        ("C-term(-0.9840)", "PEPTDIEM[Amidated@Any_C-term]", "[EP]PTDIEM", False),
    ],
)
def test_residue_order_inside_bags_is_not_compared(selection_config, assigned, prediction, bags, agrees):
    """Agree with a label when the prediction differs from it only by residue order inside its own bags."""
    config, path = selection_config
    labels = read_labels(config)
    labels.loc[labels.Spectrum == "run.b.1.1.2", "Assigned Modifications"] = assigned
    write_labels(config, labels)
    rewrite_predictions(config, "run.b", peptide_prediction_detokenized=prediction, sequence_with_bags=bags)
    assert_run_b_agreement(config, path, agrees=agrees)


@pytest.mark.parametrize(
    ("prediction", "substitutions", "agrees"),
    [
        ("EPPTIDEM", 0, False),
        ("EPPTIDEM", 1, True),
        ("EPPITDEM", 1, False),
        ("EPPITDEM", 2, True),
        ("EPPTIDE[Oxidation@M]", 1, True),
        ("PEPTIDE[Oxidation@M]", 2, False),
        ("AAAAAAAA", 2, False),
    ],
)
def test_isobaric_substitutions_agree_with_the_label(selection_config, prediction, substitutions, agrees):
    """Agree with a label reached by isobaric substitutions, not with its sequence under other modifications."""
    config, path = selection_config
    config.mass_equiv_max_substitutions = substitutions
    unmodified = prediction.replace("[Oxidation@M]", "M")
    rewrite_predictions(
        config,
        "run.b",
        peptide_prediction_detokenized=prediction,
        peptide_prediction_detokenized_unmodified=unmodified,
        sequence_with_bags=unmodified,
    )
    assert_run_b_agreement(config, path, agrees=agrees)


def test_no_valid_cutoff_keeps_reference_fasta(selection_fasta_config):
    """Predictions whose predicted error exceeds the bound from the first one accept nothing and leave the
    reference FASTA unchanged."""
    config, path = selection_fasta_config
    for name in config.acquisitions:
        rewrite_predictions(config, name, **{PREDICTION_COLUMN_CALIBRATED_SCORE: 0.5})
    run_candidate_selection(config, path)
    assert pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv").empty
    assert parse_fasta(f"{config.paths.output_dir}/extended.fasta") == parse_fasta(
        config.extend_fasta.reference_fastas[0]
    )
