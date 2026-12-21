import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.cli import candidate_selection
from alphanovo.utils.data import (
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    calibrated_score_cutoff,
)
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
    assert calibrated_score_cutoff(np.array(scores), predicted_error) == threshold


def run_candidate_selection(config, path) -> pd.DataFrame:
    """Save the configuration, run it and return the cutoff of every group."""
    OmegaConf.save(config, path)
    candidate_selection.main(path)
    return pd.read_csv(f"{config.paths.output_dir}/thresholds.csv", index_col="group")


def rewrite_predictions(config, acquisition: str, **columns) -> None:
    path = config.acquisitions[acquisition]
    pd.read_csv(path).assign(**columns).to_csv(path, index=False)


@pytest.fixture
def selection_config(tmp_path):
    """Write one prediction CSV per acquisition.

    The uncalibrated scores rank opposite to the calibrated ones, so a cutoff read from them would differ.
    """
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
    config = OmegaConf.create(
        {
            "paths": {"output_dir": str(tmp_path / "output")},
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


@pytest.mark.parametrize(("filtering", "run_b_scans"), [("pooled", [1, 2]), ("group", [1])])
def test_selection_applies_pooled_or_group_cutoffs(selection_config, filtering, run_b_scans):
    """Accept every top prediction at or above the pooled cutoff or that of its own group."""
    config, path = selection_config
    config.filtering = filtering
    summary = run_candidate_selection(config, path)
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    assert summary.columns.tolist() == ["threshold", "total", "accepted"]
    assert summary.threshold.tolist() == [0.9, 0.99, 0.97, 1.0]
    assert summary.total.tolist() == [23, 20, 2, 1]
    assert summary.accepted.tolist() == [22, 19, 1, 1]
    assert len(accepted) == (22 if filtering == "pooled" else 21)
    assert accepted.beam_rank.eq(0).all()
    assert accepted.spec_idx[accepted.raw_name == "run.b"].tolist() == run_b_scans


@pytest.mark.parametrize(
    ("sequence", "reason"),
    [
        ("  peptidek  ", None),
        ("PEPUOIDEK", "non_residue_sequence"),
        ("<mask>PEPTIDEK", "non_residue_sequence"),
        ("", "missing_sequence"),
        ("  ", "empty_sequence"),
    ],
)
def test_selection_sets_aside_predictions_without_residue_sequence(selection_config, sequence, reason):
    """Record accepted predictions a FASTA cannot hold instead of passing them to the extension."""
    config, path = selection_config
    rewrite_predictions(config, "run.c", peptide_prediction_detokenized_unmodified=sequence)
    run_candidate_selection(config, path)
    accepted = pd.read_csv(f"{config.paths.output_dir}/accepted_predictions.csv")
    excluded = pd.read_csv(f"{config.paths.output_dir}/invalid_prediction_exclusions.csv")
    assert accepted.raw_name.eq("run.c").any() == (reason is None)
    assert excluded.raw_name.tolist() == ([] if reason is None else ["run.c"])
    assert excluded.exclusion_reason.tolist() == ([] if reason is None else [reason])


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
        ("partition", "partition"),
        ("pooled_group", "reserved"),
        ("no_groups", "Group filtering requires configured groups"),
        ("calibrated_score", "1 top predictions in .*run.b.csv have no calibrated_score"),
    ],
)
def test_invalid_groups_and_scores_fail(selection_config, invalid_input, message):
    """Reject groups that do not partition the acquisitions and top predictions without a calibrated score."""
    config, path = selection_config
    if invalid_input == "partition":
        config.groups.b.append("run.a")
    elif invalid_input == "pooled_group":
        config.groups = {"pooled": list(config.acquisitions)}
    elif invalid_input == "no_groups":
        config.groups = {}
        config.filtering = "group"
    else:
        path_b = config.acquisitions["run.b"]
        predictions = pd.read_csv(path_b)
        predictions.loc[0, PREDICTION_COLUMN_CALIBRATED_SCORE] = np.nan
        predictions.to_csv(path_b, index=False)
    with pytest.raises(ValueError, match=message):
        run_candidate_selection(config, path)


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
