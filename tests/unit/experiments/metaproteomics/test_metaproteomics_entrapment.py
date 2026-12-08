import json
from collections import Counter

import pandas as pd
import pytest
from pyteomics import fasta

from alphanovo.entrapment.accepted_psms import Source
from alphanovo.entrapment.controls import (
    _composition,
    group_patterns,
    matching_patterns,
    prediction_universe,
    write_interleaved_database,
)
from alphanovo.entrapment.panels import MAX_SHUFFLE_FILTER_ATTEMPTS, build_shuffled_pairs
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.metaproteome_inputs import prepare_pooled_controls
from experiments.metaproteomics_explorations.metaproteome_search_results import entrapment_estimates, resolve_sources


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
    patterns = group_patterns({pattern}, {_composition(normalize_peptide_sequence(control))})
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
    sequences, patterns = prediction_universe([path], {9, 10}, 1)
    assert sequences == {"ACDEFGHIK", "PEPTAGIDEK", "PEPTGAIDEK"}
    assert patterns == {"ACDE[FG]HIK", "PEPT[AG]IDEK", "[PEPTGAIDEK]"}
    assert matching_patterns({"PEPTGAIDEK"}, group_patterns(patterns, {_composition("PEPTGAIDEK")})).keys() == {
        "PEPTGAIDEK"
    }


def test_control_screen_requires_bag_evidence_at_candidate_lengths(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["IMK", "PEPTIDES", "ACD", "ALK"],
            "sequence_with_bags": ["L[MK]", "", "AKD", "AIK"],
        }
    ).to_csv(path, index=False)
    sequences, patterns = prediction_universe([path], {3}, 1)
    assert sequences == {"IMK", "PEPTIDES", "ACD", "AIK"}
    assert patterns == {"I[MK]", "AKD"}
    with pytest.raises(ValueError, match="Missing prediction bags"):
        prediction_universe([path], {8}, 1)


def test_shuffle_redraw_is_deterministic_and_keeps_all_targets():
    targets = ["ACDEFGHIK", "PEPTAGIDEK"]

    def accept(candidates):
        return {sequence for _, sequence in candidates}

    first, _, _ = build_shuffled_pairs(targets, set(targets), accept)
    control = first[0][1]
    patterns = {control[:2] + "[" + control[2:4] + "]" + control[4:]}
    patterns = group_patterns(patterns, {_composition(normalize_peptide_sequence(target)) for target in targets})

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
    targets = tmp_path / "targets.faa"
    targets.write_text(">a|alphanovo_1\nACDEFGHIK\n>a|alphanovo_2\nESDNFPFFER\n>a|alphanovo_3\nINAEHSNIHK\n")
    reference = tmp_path / "reference.faa"
    reference.write_text(">ref\nMPEPTIDEK\n")
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ACDEFGHIK", "ESDNFPFFER", "INAEHSNIHK"],
            "sequence_with_bags": ["ACDE[FG]HIK", "[ESDNFPFFER]", "[INAEHSNIH]K"],
            "uncalibrated_score": [0.99, 0.99, 0.99],
        }
    ).to_csv(predictions, index=False)
    config = {
        "paths": {"output_dir": str(tmp_path / "run")},
        "workflow": {"stages": {"prepare": {"cpus_per_task": 1}}},
    }
    return config, {"runs": [{"prediction": str(predictions)}]}, targets, reference


def test_candidates_without_a_control_stay_unpaired_and_all_predictions_still_exclude(control_inputs, tmp_path):
    config, inputs, targets, reference = control_inputs
    receipt = prepare_pooled_controls(config, inputs, targets, reference)
    assert receipt["T_A"] == ["ACDEFGHIK"]
    assert receipt["n_candidates"] == 3
    assert receipt["dropped_unshufflable_targets"] == ["ESDNFPFFER", "INAEHSNIHK"]
    assert receipt["prediction_universe_sequences"] == receipt["prediction_universe_bag_patterns"] == 3
    saved = json.loads((tmp_path / "run" / "search_inputs" / "pooled_controls.json").read_text())
    assert saved["pairs"] == [list(pair) for pair in receipt["pairs"]]

    reference_decoys = tmp_path / "reference_decoys.faa"
    reference_decoys.write_text(">ref\nMPEPTIDEK\n>rev_ref\nKEDITPEPM\n")
    database = tmp_path / "search_inputs" / "pooled.faa"
    database.parent.mkdir()
    write_interleaved_database(targets, reference_decoys, receipt["pairs"], database)
    headers = [header for header, _ in fasta.read(str(database)) if not header.startswith("rev_")]
    control = "a|entrap_pooled_ACDEFGHIK|entrap_pooled_ACDEFGHIK"
    assert headers == ["ref", "a|alphanovo_1", control, "a|alphanovo_2", "a|alphanovo_3"]
    assert sorted(path.name for path in database.parent.iterdir()) == ["pooled.faa"]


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
        "dropped_unshufflable_targets": ["AAAAK"],
    }


def _matches(rows):
    frame = pd.DataFrame(rows, columns=["sequence", "probability", "source"])
    return frame.assign(normalized_sequence=frame["sequence"].map(normalize_peptide_sequence))


@pytest.fixture
def matches():
    return _matches(
        [
            ("ACDEFGHLK", 0.99, Source.APPENDED),
            ("ACDEFGHIK", 0.999, Source.APPENDED),
            ("GFEDCAHIK", 0.99, Source.CONTROL),
            ("GATPEPIDEK", 0.98, Source.CONTROL),
            ("PEPTAGIDEK", 0.999, Source.REFERENCE),
            ("PEPTAGLDEK", 0.999, Source.APPENDED),
            ("A" * 29 + "GK", 0.999, Source.APPENDED),
        ]
    )


def test_controls_and_candidates_of_one_peptide_are_shared():
    rows = _matches(
        [
            ("ACDEFGHIK", 0.99, Source.APPENDED),
            ("ACDEFGHLK", 0.99, Source.CONTROL),
            ("PEPTAGIDEK", 0.99, Source.APPENDED),
            ("PEPTAGIDEK", 0.99, Source.REFERENCE),
            ("GFEDCAHIK", 0.99, Source.CONTROL),
            ("GATPEPIDEK", 0.99, Source.SHARED),
        ]
    )
    resolved = resolve_sources(rows["normalized_sequence"], rows["source"])
    assert resolved.tolist() == ["shared", "shared", "appended", "reference", "control", "shared"]


def test_estimate_counts_paired_intact_peptides_under_both_filters(panel, matches):
    result = entrapment_estimates(matches, panel, min_length=9, max_length=30)
    search_fdr, probability = result["estimates"]
    assert (result["panel_pairs"], result["unpaired_candidates"]) == (2, 1)
    assert (search_fdr["N_T"], search_fdr["N_E"], search_fdr["N_E_over_T"]) == (1, 2, 0)
    assert search_fdr["combined"] == pytest.approx(400 / 3)
    assert search_fdr["excluded"] == {
        "control_psms": 2,
        "control_peptides": 2,
        "shared_psms": 0,
        "shared_peptides": 0,
    }
    assert (probability["N_T"], probability["N_E"]) == (1, 1)
    assert result["discovered_candidates"]["with_accept_probability"] == ["ACDEFGHIK"]


def test_shared_candidates_are_not_discovered(panel, matches):
    shared = pd.concat([matches, _matches([("ACDEFGHLK", 0.995, Source.CONTROL)])], ignore_index=True)
    result = entrapment_estimates(shared, panel, min_length=9, max_length=30)
    assert [estimate["N_T"] for estimate in result["estimates"]] == [0, 0]
    assert result["estimates"][1]["excluded"]["shared_psms"] == 3
    assert result["estimates"][1]["excluded"]["shared_peptides"] == 1
