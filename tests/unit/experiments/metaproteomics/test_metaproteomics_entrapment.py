import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from pyteomics import fasta

from alphanovo.entrapment.controls import (
    group_patterns,
    matching_patterns,
    prediction_universe,
    write_interleaved_database,
)
from alphanovo.entrapment.panels import MAX_SHUFFLE_FILTER_ATTEMPTS, build_shuffled_pairs
from experiments.entrapment.dda import load_accepted, sweep_rows
from experiments.metaproteomics_explorations.entrapment import prepare_controls


@pytest.mark.parametrize(
    ("pattern", "control", "matches"),
    [
        ("ACDE[FG]HIK", "ACDEGFHIK", True),
        ("ACDE[FG]HLK", "ACDEGFHIK", True),
        ("ACDE[FG]HIK", "GFEDCAHIK", False),
        ("ACDE[FG]HIK", "ACDEGFHIKR", False),
        ("A[CD]E[FG]H[IK]", "ADCEGFHIK", True),
        ("[ACDEFGHIK]", "GFEDCAHIK", True),
        ("[AACDEFGIK]", "GFEDCAHIK", False),
    ],
)
def test_controls_exclude_complete_patterns_even_without_anchors(pattern, control, matches):
    patterns = group_patterns({pattern})
    assert (control in matching_patterns({control}, patterns)) is matches


def test_prediction_exclusion_includes_low_scores_and_every_beam(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "PEPTAGIDEK", "PEPTGAIDEK"],
            "sequence_with_bags": ["ACDE[FG]HIK", "PEPT[AG]IDEK", "[PEPTGAIDEK]"],
            "uncalibrated_score": [0.99, 0.1, -0.7],
            "beam_rank": [0, 5, 9],
        }
    ).to_csv(path, index=False)
    sequences, patterns = prediction_universe([path])
    assert sequences == {"ACDEFGHIK", "PEPTAGIDEK", "PEPTGAIDEK"}
    assert patterns == {"ACDE[FG]HIK", "PEPT[AG]IDEK", "[PEPTGAIDEK]"}
    assert matching_patterns({"PEPTGAIDEK"}, group_patterns(patterns)).keys() == {"PEPTGAIDEK"}


def test_control_screen_requires_bag_evidence_at_candidate_lengths(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["IMK", "PEPTIDES", "ACD", "ALK"],
            "sequence_with_bags": ["L[MK]", "", "AKD", "AIK"],
        }
    ).to_csv(path, index=False)
    sequences, patterns = prediction_universe([path], required_bag_lengths={3})
    assert sequences == {"IMK", "PEPTIDES", "ACD", "AIK"}
    assert patterns == {"I[MK]", "AKD"}
    with pytest.raises(ValueError, match="Missing prediction bags"):
        prediction_universe([path], required_bag_lengths={8})


def test_shuffle_redraw_is_deterministic_and_keeps_all_targets():
    targets = ["ACDEFGHIK", "PEPTAGIDEK"]

    def accept(candidates):
        return {sequence for _, sequence in candidates}

    first, _, _ = build_shuffled_pairs(targets, set(targets), accept)
    control = first[0][1]
    patterns = {control[:2] + "[" + control[2:4] + "]" + control[4:]}
    patterns = group_patterns(patterns)

    def reject_compatible(candidates):
        sequences = {sequence for _, sequence in candidates}
        return sequences - matching_patterns(sequences, patterns).keys()

    pairs, iterations, dropped = build_shuffled_pairs(targets, set(targets), reject_compatible)
    assert pairs == build_shuffled_pairs(list(reversed(targets)), set(targets), reject_compatible)[0]
    assert not dropped
    assert iterations[0]["rejected_count"] >= 1
    assert control not in dict(pairs).values()
    assert {parent for parent, _ in pairs} == set(targets)
    assert all(Counter(parent) == Counter(shuffle) and parent[-1] == shuffle[-1] for parent, shuffle in pairs)


@pytest.fixture
def control_inputs(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    (source / "inputs").mkdir(parents=True)
    (output / "inputs").mkdir(parents=True)
    scratch = output / "scratch"
    scratch.mkdir()
    targets = source / "targets.faa"
    targets.write_text(">a|alphanovo_1\nACDEFGHIK\n>a|alphanovo_2\nESDNFPFFER\n>a|alphanovo_3\nINAEHSNIHK\n")
    reference = source / "reference.faa"
    reference.write_text(">ref\nMPEPTIDEK\n")
    predictions = source / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "ESDNFPFFER", "INAEHSNIHK"],
            "sequence_with_bags": ["ACDE[FG]HIK", "[ESDNFPFFER]", "[INAEHSNIH]K"],
            "uncalibrated_score": [0.99, 0.99, 0.99],
        }
    ).to_csv(predictions, index=False)
    (source / "inputs" / "COMPLETE.json").write_text(json.dumps({"runs": [{"prediction": str(predictions)}]}))
    config = {
        "source_root": str(source),
        "paths": {"output_dir": str(output)},
        "scratch_root": str(scratch),
        "workflow": {"stages": {"prepare": {"cpus_per_task": 1}}},
    }
    prepared = {
        "candidate_populations": {"pooled": {"targets": str(targets), "retention": str(source / "retention.json")}},
        "common_reference": str(reference),
        "selection": {"fdr": 0.05},
    }
    return config, prepared


def test_candidates_without_a_control_are_dropped_and_all_predictions_still_exclude(control_inputs):
    config, prepared = control_inputs
    source = Path(prepared["candidate_populations"]["pooled"]["targets"])
    original = source.read_bytes()
    receipt = prepare_controls(config, prepared)
    assert receipt["T_A"] == ["ACDEFGHIK"]
    assert receipt["n_source_target"] == 3
    assert receipt["n_target"] == receipt["n_entrap"] == 1
    assert receipt["dropped_unshufflable_targets"] == ["ESDNFPFFER", "INAEHSNIHK"]
    assert receipt["prediction_universe_sequences"] == receipt["prediction_universe_bag_patterns"] == 3
    assert list(fasta.read(receipt["inputs"]["targets"])) == [("a|alphanovo_1", "ACDEFGHIK")]
    assert source.read_bytes() == original


def test_retries_screen_only_new_controls():
    checked = set()
    passes = []

    def screen(candidates):
        sequences = {sequence for _, sequence in candidates}
        assert not sequences & checked
        checked.update(sequences)
        passes.append(len(candidates))
        return {sequence for target, sequence in candidates if target == "ACDEFGHIK" or len(passes) > 1}

    targets = {"ACDEFGHIK", "PEPTAGIDEK"}
    pairs, _, missing = build_shuffled_pairs(sorted(targets), targets, screen)
    assert not missing
    assert {target for target, _ in pairs} == targets
    assert len(passes) == 2


def test_target_is_dropped_after_the_rejection_limit():
    passes = []

    def reject(candidates):
        passes.append(candidates)
        return set()

    pairs, iterations, dropped = build_shuffled_pairs(["ACDEFGHIK"], {"ACDEFGHIK"}, reject)
    assert pairs == []
    assert dropped == ["ACDEFGHIK"]
    assert len(passes) == len(iterations) == MAX_SHUFFLE_FILTER_ATTEMPTS
    assert len({control for candidates in passes for _, control in candidates}) == len(passes)


def test_target_without_a_permitted_shuffle_is_dropped_before_screening():
    pairs, _, dropped = build_shuffled_pairs(["AAAAK"], {"AAAAK"}, lambda candidates: pytest.fail("screened"))
    assert pairs == []
    assert dropped == ["AAAAK"]


@pytest.mark.parametrize("control", ["GFEDCAHIK", "IHGFEDCAK"])
def test_database_interleaves_controls_and_uses_shared_decoy_exclusions(tmp_path, control):
    target = tmp_path / "targets.faa"
    reference = tmp_path / "reference.faa"
    database = tmp_path / "search.faa"
    target.write_text(">a|alphanovo_pooled_ACDEFGHIK|alphanovo_pooled_ACDEFGHIK\nACDEFGHIK\n")
    reference.write_text(">reference\nMPEPTIDEK\n>rev_reference\nKEDITPEPM\n")
    write_interleaved_database(target, reference, [("ACDEFGHIK", control)], database)
    records = list(fasta.read(str(database)))
    assert records[:2] == [("reference", "MPEPTIDEK"), ("rev_reference", "KEDITPEPM")]
    assert records[2:4] == [
        ("a|alphanovo_pooled_ACDEFGHIK|alphanovo_pooled_ACDEFGHIK", "ACDEFGHIK"),
        ("a|entrap_pooled_ACDEFGHIK|entrap_pooled_ACDEFGHIK", control),
    ]
    if control == "IHGFEDCAK":
        assert len(records) == 4
    else:
        assert records[4:] == [
            ("rev_a|alphanovo_pooled_ACDEFGHIK|alphanovo_pooled_ACDEFGHIK", "IHGFEDCAK"),
            ("rev_a|entrap_pooled_ACDEFGHIK|entrap_pooled_ACDEFGHIK", control[-2::-1] + control[-1]),
        ]


@pytest.fixture
def panel():
    return {
        "target": "pooled",
        "entrap": "shuffled",
        "T_A": ["ACDEFGHIK", "PEPTAGIDEK", "A" * 29 + "GK"],
        "E_A": ["GFEDCAHIK", "GATPEPIDEK", "G" + "A" * 29 + "K"],
        "pairs": [
            ("ACDEFGHIK", "GFEDCAHIK"),
            ("PEPTAGIDEK", "GATPEPIDEK"),
            ("A" * 29 + "GK", "G" + "A" * 29 + "K"),
        ],
    }


@pytest.fixture
def hits(tmp_path):
    path = tmp_path / "psm.tsv"
    rows = [
        ("run1.1.1.2", "ACDEFGHLK", 0.99, "a|alphanovo_1", ""),
        ("run2.2.2.3", "ACDEFGHIK", 0.99, "a|alphanovo_1", "rev_a|alphanovo_1"),
        ("run1.3.3.2", "GFEDCAHIK", 0.99, "a|entrap_1", ""),
        ("run2.4.4.2", "GATPEPIDEK", 0.98, "a|entrap_2", ""),
        ("run1.5.5.2", "PEPTAGIDEK", 0.999, "a|alphanovo_2", "sp|reference"),
        ("run1.6.6.2", "PEPTAGIDEK", 0.999, "rev_a|entrap_2", ""),
        ("run1.7.7.2", "ACDEFGHIKR", 0.999, "a|alphanovo_3", ""),
        ("run1.8.8.2", "A" * 29 + "GK", 0.999, "a|alphanovo_3", ""),
    ]
    pd.DataFrame(rows, columns=["Spectrum", "Peptide", "Probability", "Protein", "Mapped Proteins"]).to_csv(
        path, sep="\t", index=False
    )
    return load_accepted(path, {"run1", "run2", "run3"})


def test_counts_whole_peptides_once_and_keeps_probability_ties(panel, hits):
    (before, after), _ = sweep_rows(panel, {0.01: hits}, max_length=30)
    assert (before["N_T"], before["N_E"], before["N_E_without_T"], before["N_E_over_T"]) == (1, 2, 1, 0)
    assert before["combined"] == pytest.approx(400 / 3)
    assert (after["N_T"], after["N_E"], after["N_E_over_T"]) == (1, 1, 0)
