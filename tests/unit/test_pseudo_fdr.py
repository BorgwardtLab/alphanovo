from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.cli import pseudo_fdr
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.metrics import MassRecallAtFDR


@pytest.mark.parametrize(
    ("matches", "scores", "fdr", "threshold", "recall"),
    [
        ([True] * 19 + [False], list(range(20, 0, -1)), 0.05, 1, 0.95),
        ([False] + [True] * 19, list(range(20, 0, -1)), 0.05, 1, 0.95),
        ([True, False], [0.9, 0.9], 0.05, float("inf"), 0),
        ([False, True], [0.9, 0.9], 0.05, float("inf"), 0),
        ([False], [1.0], 0.05, float("inf"), 0),
        ([True, True], [1.0, 1.0], 0.05, 1.0, 1.0),
        ([True, False], [0.9, 0.8], 0, 0.9, 0.5),
        ([True, False], [0.9, 0.8], 0.5, 0.8, 0.5),
        ([False], [-0.2], 1, -0.2, 0),
    ],
)
def test_inclusive_cutoff(matches, scores, fdr, threshold, recall, alphabet, batch_converter):
    """Preserve mass matching and evaluate only inclusive score boundaries."""
    labels = {"mods": [""] * len(matches), "mod_sites": [""] * len(matches)}
    _, targets = batch_converter({"sequence": ["PEPTIDE"] * len(matches), **labels})
    _, predictions = batch_converter({"sequence": ["PEPTIDE" if match else "AAAAAAA" for match in matches], **labels})
    metric = MassRecallAtFDR(alphabet, fdr=fdr)
    peptide_matches = metric.get_peptide_matches(targets, predictions)
    assert peptide_matches == matches
    assert metric.find_recall_at_fdr(peptide_matches, scores) == pytest.approx((recall, threshold))


def test_empty_population_has_no_cutoff(alphabet):
    """An empty labelled population accepts nothing."""
    assert MassRecallAtFDR(alphabet).find_recall_at_fdr([], []) == (0, float("inf"))


def run_pseudo_fdr(config, path) -> pd.DataFrame:
    """Save the configuration, run it and return the cutoff of every group."""
    OmegaConf.save(config, path)
    pseudo_fdr.main(path)
    return pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")


def read_labels(config) -> pd.DataFrame:
    return pd.read_csv(config.psm_reports[0], sep="\t", keep_default_na=False)


def write_labels(config, labels: pd.DataFrame) -> None:
    labels.to_csv(config.psm_reports[0], sep="\t", index=False)


def rewrite_predictions(config, acquisition: str, **columns) -> None:
    path = config.acquisitions[acquisition]
    pd.read_csv(path).assign(**columns).to_csv(path, index=False)


@pytest.fixture
def pseudo_fdr_config(tmp_path):
    """Write one prediction CSV per acquisition, with modified, wrong and missing labels."""
    report = tmp_path / "psm.tsv"
    acquisitions = {}
    for name, scores in {"run.a": [0.9] * 19 + [0.8], "run.b": [0.8, 1.0], "run.c": [1.0]}.items():
        frame = pd.DataFrame({"spec_idx": range(1, len(scores) + 1), "score": scores})
        frame["prec_mz"] = 500.0 + frame.spec_idx
        frame["beam_rank"] = 0
        frame["peptide_prediction_detokenized_unmodified"] = "PEPTIDEM"
        frame["peptide_prediction_detokenized"] = "PEPTIDE[Oxidation@M]"
        frame["sequence_with_bags"] = "PEPTIDEM"
        if name == "run.a":
            frame = pd.concat([frame, frame.iloc[[0]].assign(beam_rank=1, score=1)])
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
    return config, tmp_path / "pseudo_fdr.yaml"


@pytest.fixture
def pseudo_fdr_fasta_config(pseudo_fdr_config):
    """Add unlabelled peptides spanning cutoffs and the existing FASTA filters."""
    config, path = pseudo_fdr_config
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
        columns=["raw_name", "spec_idx", "score", "peptide_prediction_detokenized_unmodified"],
    )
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


@pytest.mark.parametrize(("filtering", "count"), [("pooled", 22), ("group", 20)])
@pytest.mark.parametrize("search", [False, True])
def test_pseudo_fdr_groups_and_search(pseudo_fdr_config, monkeypatch, filtering, count, search):
    """Apply pooled or group cutoffs, with or without a preceding search."""
    config, path = pseudo_fdr_config
    config.filtering = filtering
    report = config.psm_reports[0]
    submit, worker = Mock(), Mock()
    monkeypatch.setattr(pseudo_fdr, "submit_stages", submit)
    monkeypatch.setattr(pseudo_fdr, "run_dda_search", worker)
    if search:
        search_path = path.with_name("search.yaml")
        OmegaConf.save(
            OmegaConf.create({"paths": {"output_dir": "search", "scratch_root": None}, "workflow": {}}), search_path
        )
        config.search = str(search_path)
        del config.psm_reports
        finder = Mock(return_value=[report])
        monkeypatch.setattr(pseudo_fdr, "find_psm_reports", finder)
    OmegaConf.save(config, path)
    pseudo_fdr.main(path)
    if search:
        submitted, steps, calls, _ = submit.call_args.args
        assert steps == (pseudo_fdr.DDASearchStep.SEARCH,)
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
    assert summary.threshold.tolist() == [0.8, 0.9, float("inf"), 1.0]
    assert summary.labelled["pooled"] == summary.accepted_labelled["pooled"] == 21
    assert summary.accepted["pooled"] == 22
    assert (summary.accepted["pooled"] if filtering == "pooled" else summary.accepted.drop("pooled").sum()) == count
    assert summary.agreement["pooled"] == pytest.approx(20 / 21)


@pytest.mark.parametrize("max_substitutions", [0, 1])
def test_pseudo_fdr_keeps_abstained_spectra_in_labelled_counts(pseudo_fdr_config, max_substitutions):
    config, path = pseudo_fdr_config
    config.fdr = 0
    config.mass_equiv_max_substitutions = max_substitutions
    prediction_path = config.acquisitions["run.a"]
    predictions = pd.read_csv(prediction_path)
    abstained = predictions.spec_idx.eq(1) & predictions.beam_rank.eq(0)
    predictions.loc[abstained, "score"] = float("nan")
    predictions.loc[
        abstained, ["peptide_prediction_detokenized", "peptide_prediction_detokenized_unmodified", "sequence_with_bags"]
    ] = ""
    predictions.to_csv(prediction_path, index=False)
    OmegaConf.save(config, path)

    pseudo_fdr.main(path)

    summary = pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")
    assert summary.loc["a", ["total", "labelled", "accepted_labelled"]].tolist() == [20, 19, 18]
    assert summary.loc["a", "threshold"] == pytest.approx(0.9)
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    assert set(accepted.loc[accepted.raw_name.eq("run.a"), "spec_idx"]) == set(range(2, 20))


@pytest.mark.parametrize(
    ("filtering", "fdr", "full_coverage", "score_offset", "expected"),
    [
        ("pooled", 0.05, False, 0, {"ACDEFGHIK", "VVVVVVVVK", "KIMNPQRST", "FFFFFFFFK", "TTTTTTTTK"}),
        ("group", 0.05, False, 0, {"ACDEFGHIK", "KIMNPQRST", "TTTTTTTTK"}),
        ("group", 0.05, True, 0, {"ACDEFGHIK", "TTTTTTTTK"}),
        ("pooled", 0, False, 0, {"ACDEFGHIK", "KIMNPQRST", "FFFFFFFFK", "TTTTTTTTK"}),
        ("group", 0.05, False, -1, {"ACDEFGHIK", "KIMNPQRST", "TTTTTTTTK"}),
    ],
)
def test_pseudo_fdr_extends_one_fasta(pseudo_fdr_fasta_config, filtering, fdr, full_coverage, score_offset, expected):
    """Append the accepted union after reference matching, I/L deduplication and coverage filtering."""
    config, path = pseudo_fdr_fasta_config
    config.filtering = filtering
    config.fdr = fdr
    config.extend_fasta.options.require_full_coverage = full_coverage
    for prediction_path in config.acquisitions.values():
        predictions = pd.read_csv(prediction_path)
        predictions["score"] += score_offset
        predictions.to_csv(prediction_path, index=False)
    run_pseudo_fdr(config, path)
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
        ("rejected_report", "No accepted labels for configured acquisitions"),
    ],
)
def test_invalid_labels_and_groups_fail(pseudo_fdr_config, invalid_input, message):
    """Reject ambiguous or unsupported labels, unknown prediction tokens and inconsistent groups."""
    config, path = pseudo_fdr_config
    labels = read_labels(config)
    if invalid_input == "group":
        config.groups.b.append("run.a")
    elif invalid_input == "unknown_token":
        rewrite_predictions(config, "run.b", peptide_prediction_detokenized="PEPTIDE[Unknown@M]")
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
        run_pseudo_fdr(config, path)


@pytest.mark.parametrize(
    ("search_output", "keep_reports", "message"),
    [("search", True, "remove psm_reports"), (None, False, "output directories must differ")],
)
def test_search_settings_fail_before_submission(pseudo_fdr_config, monkeypatch, search_output, keep_reports, message):
    """Reject report paths the search writes itself, and a shared output directory, before submitting."""
    config, path = pseudo_fdr_config
    search_path = path.with_name("search.yaml")
    output = search_output or config.paths.output_dir
    OmegaConf.save(
        OmegaConf.create({"paths": {"output_dir": output, "scratch_root": None}, "workflow": {}}), search_path
    )
    config.search = str(search_path)
    if not keep_reports:
        del config.psm_reports
    submit = Mock()
    monkeypatch.setattr(pseudo_fdr, "submit_stages", submit)
    with pytest.raises(ValueError, match=message):
        run_pseudo_fdr(config, path)
    submit.assert_not_called()


@pytest.mark.parametrize(
    ("assigned", "prediction", "bags", "threshold"),
    [
        ("", "EPPTIDEM", "[EP]PTIDEM", 0.8),
        ("", "EPPTIDEM", "EPPTIDEM", float("inf")),
        ("", "PEPTDIEM", "[EP]PTDIEM", float("inf")),
        ("N-term(42.0106)", "[Acetyl@Any_N-term]EPPTIDEM", "[EP]PTIDEM", 0.8),
        ("C-term(-0.9840)", "EPPTIDEM[Amidated@Any_C-term]", "[EP]PTIDEM", 0.8),
        ("C-term(-0.9840)", "PEPTDIEM[Amidated@Any_C-term]", "[EP]PTDIEM", float("inf")),
    ],
)
def test_residue_order_inside_bags_is_not_compared(pseudo_fdr_config, assigned, prediction, bags, threshold):
    """Agree with a label when the prediction differs from it only by residue order inside its own bags."""
    config, path = pseudo_fdr_config
    labels = read_labels(config)
    labels.loc[labels.Spectrum == "run.b.1.1.2", "Assigned Modifications"] = assigned
    write_labels(config, labels)
    rewrite_predictions(config, "run.b", peptide_prediction_detokenized=prediction, sequence_with_bags=bags)
    assert run_pseudo_fdr(config, path).threshold["b"] == threshold


@pytest.mark.parametrize(
    ("prediction", "substitutions", "threshold"),
    [
        ("EPPTIDEM", 0, float("inf")),
        ("EPPTIDEM", 1, 0.8),
        ("EPPITDEM", 1, float("inf")),
        ("EPPITDEM", 2, 0.8),
        ("EPPTIDE[Oxidation@M]", 1, 0.8),
        ("PEPTIDE[Oxidation@M]", 2, float("inf")),
        ("AAAAAAAA", 2, float("inf")),
    ],
)
def test_isobaric_substitutions_agree_with_the_label(pseudo_fdr_config, prediction, substitutions, threshold):
    """Agree with a label reached by isobaric substitutions, not with its sequence under other modifications."""
    config, path = pseudo_fdr_config
    config.mass_equiv_max_substitutions = substitutions
    unmodified = prediction.replace("[Oxidation@M]", "M")
    rewrite_predictions(
        config,
        "run.b",
        peptide_prediction_detokenized=prediction,
        peptide_prediction_detokenized_unmodified=unmodified,
        sequence_with_bags=unmodified,
    )
    assert run_pseudo_fdr(config, path).threshold["b"] == threshold
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    assert "label_sequence" not in accepted.columns


def test_no_valid_cutoff_keeps_reference_fasta(pseudo_fdr_fasta_config):
    """Labels that never agree accept no predictions and leave the reference FASTA unchanged."""
    config, path = pseudo_fdr_fasta_config
    write_labels(config, read_labels(config).assign(Peptide="AAAAAAAA", **{"Assigned Modifications": ""}))
    run_pseudo_fdr(config, path)
    assert pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv").empty
    assert parse_fasta(f"{config.paths.output_dir}/extended.fasta") == parse_fasta(
        config.extend_fasta.reference_fastas[0]
    )
