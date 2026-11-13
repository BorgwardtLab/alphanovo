"""Shared mass scoring, including chemistry outside a model vocabulary."""

import numpy as np
import pytest
import torch

from alphanovo.utils.mass_metrics import (
    mass_aa_match_count,
    mass_match_counts,
    mass_peptide_match,
    mass_precision_recall,
    precision_recall_from_counts,
)
from alphanovo.utils.metrics import MassPrecisionRecall, MassPrecisionRecallBatched


@pytest.mark.parametrize(
    ("target", "prediction", "matched", "peptide_match"),
    [
        ([345.678, 123.456], [345.678, 123.456], 2, True),
        ([100.0, 110.0, 120.0], [100.0, 110.0], 2, False),
        ([100.0, 100.0, 110.0], [200.0, 110.0], 1, False),
        ([200.0, 110.0], [100.0, 100.0, 110.0], 1, False),
        ([100.0, 110.0, 120.0], [100.0, np.nan, 120.0], 1, False),
        ([100.0, 110.0], [np.nan, 110.0], 0, False),
        ([100.0], [], 0, False),
        ([], [100.0], 0, False),
        ([], [], 0, False),
    ],
)
def test_mass_counts_preserve_alignment_and_populations(target, prediction, matched, peptide_match):
    counts = mass_match_counts([target], [prediction])
    expected = {
        "aa_target": [len(target)],
        "aa_predicted": [len(prediction)],
        "aa_matched": [matched],
        "pep_target": [1],
        "pep_emitted": [int(bool(prediction))],
        "pep_matched": [int(peptide_match)],
    }
    assert {name: values.tolist() for name, values in counts.items()} == expected
    assert mass_aa_match_count(target, prediction) == matched
    assert mass_peptide_match(target, prediction) is peptide_match


@pytest.mark.parametrize(
    ("target", "prediction", "tolerances", "matched"),
    [
        ([0.125], [0.225], {}, 0),
        ([0.125], [np.nextafter(0.225, 0.125)], {}, 1),
        ([64.0] * 16, [64.03125] * 16, {}, 15),
        ([64.0] * 16, [64.03125] * 16, {"cum_mass_threshold": np.nextafter(0.5, 1.0)}, 16),
        ([100.0], [100.125], {"ind_mass_threshold": 0.125}, 0),
        ([100.0], [100.125], {"ind_mass_threshold": np.nextafter(0.125, 1.0)}, 1),
    ],
)
def test_mass_tolerances_are_exclusive(target, prediction, tolerances, matched, alphabet):
    expected = {
        "aa_prec": matched / len(prediction),
        "aa_recall": matched / len(target),
        "pep_recall": float(matched == len(target)),
        "pep_precision": float(matched == len(target)),
    }
    assert mass_precision_recall([target], [prediction], **tolerances) == expected
    assert mass_aa_match_count(target, prediction, **tolerances) == matched
    assert mass_peptide_match(target, prediction, **tolerances) is (matched == len(target))
    assert MassPrecisionRecall(alphabet, **tolerances).compute_masses([prediction], [target]) == expected
    batched = MassPrecisionRecallBatched(alphabet, **tolerances)
    batched.update_masses([prediction], [target])
    assert {name: float(value) for name, value in batched.compute().items()} == pytest.approx(expected)


@pytest.mark.parametrize(
    ("targets", "predictions", "expected"),
    [
        ([], [], {"aa_prec": 1.0, "aa_recall": np.nan, "pep_recall": np.nan, "pep_precision": 1.0}),
        ([[]], [[]], {"aa_prec": 1.0, "aa_recall": np.nan, "pep_recall": 0.0, "pep_precision": 1.0}),
        ([[100.0]], [[]], {"aa_prec": 1.0, "aa_recall": 0.0, "pep_recall": 0.0, "pep_precision": 1.0}),
        (
            [[345.678, 123.456], [100.0, 110.0], [100.0, 110.0], [100.0]],
            [[345.678, 123.456], [100.0], [100.0, np.nan], []],
            {"aa_prec": 4 / 5, "aa_recall": 4 / 7, "pep_recall": 1 / 4, "pep_precision": 1 / 3},
        ),
    ],
)
def test_scalar_array_and_tensor_reductions_share_empty_and_emitted_denominators(targets, predictions, expected):
    counts = {name: int(values.sum()) for name, values in mass_match_counts(targets, predictions).items()}
    assert mass_precision_recall(targets, predictions) == pytest.approx(expected, nan_ok=True)
    assert precision_recall_from_counts(**counts) == pytest.approx(expected, nan_ok=True)
    tensors = {name: torch.tensor(count) for name, count in counts.items()}
    result = precision_recall_from_counts(**tensors)
    assert all(isinstance(value, torch.Tensor) and value.device.type == "cpu" for value in result.values())
    assert {name: float(value) for name, value in result.items()} == pytest.approx(expected, nan_ok=True)
    arrays = {name: np.asarray([count, 0]) for name, count in counts.items()}
    with np.errstate(divide="raise", invalid="raise"):
        result = precision_recall_from_counts(**arrays)
    for name, values in result.items():
        empty = 1.0 if name in {"aa_prec", "pep_precision"} else np.nan
        assert values.dtype == np.float64
        np.testing.assert_array_equal(values, [expected[name], empty])


@pytest.mark.parametrize("targets", [[], [[100.0], [110.0]]])
@pytest.mark.parametrize("scorer", [mass_match_counts, mass_precision_recall])
def test_mass_batches_require_equal_lengths(targets, scorer):
    with pytest.raises(ValueError, match="equal lengths"):
        scorer(targets, [[100.0]])


@pytest.fixture
def metric_inputs(alphabet):
    targets = [torch.tensor(alphabet.encode("ACD", "Acetyl@Any_N-term", "0"))] * 3
    predictions = [targets[0], torch.tensor([alphabet.mask_idx]), torch.tensor([], dtype=torch.long)]
    return targets, predictions


@pytest.mark.parametrize("entry", ["tokens", "masses"])
def test_batched_updates_invalidate_computed_values_and_reset_counts(alphabet, metric_inputs, entry):
    targets, predictions = metric_inputs
    metric = MassPrecisionRecallBatched(alphabet)
    update = metric.update
    if entry == "masses":
        targets = alphabet.get_residue_masses(targets)
        predictions = alphabet.get_residue_masses(predictions)
        update = metric.update_masses
    update(predictions[:1], targets[:1])
    assert {name: float(value) for name, value in metric.compute().items()} == dict.fromkeys(
        ("aa_prec", "aa_recall", "pep_recall", "pep_precision"), 1.0
    )
    update(predictions[1:], targets[1:], conf=torch.tensor([np.nan, -1.0]))
    expected = {"aa_prec": 3 / 4, "aa_recall": 1 / 3, "pep_recall": 1 / 3, "pep_precision": 1 / 2}
    assert {name: float(value) for name, value in metric.compute().items()} == pytest.approx(expected)
    assert metric.update_count == 2
    metric.reset()
    assert metric.update_count == 0
    assert all(count.device == metric.device and count.item() == 0 for count in metric.metric_state.values())
    update([], [])
    empty = {"aa_prec": 1.0, "aa_recall": np.nan, "pep_recall": np.nan, "pep_precision": 1.0}
    assert {name: float(value) for name, value in metric.compute().items()} == pytest.approx(empty, nan_ok=True)
    update(predictions, targets)
    assert {name: float(value) for name, value in metric.compute().items()} == pytest.approx(expected)


@pytest.mark.parametrize(
    ("target", "prediction", "matched"),
    [
        ([128.05858], [128.09496], True),  # Q/K
        ([131.04049 + 15.994915], [147.06841], True),  # oxidized M/F
        ([71.03711 + 42.010565], [113.08406], True),  # acetyl-A/L
        ([57.02146 + 42.010565], [99.06841], True),  # acetyl-G/V
        ([114.04293], [57.02146, 57.02146], False),  # N/GG
        ([186.07931], [57.02146, 129.04259], False),  # W/GE
        ([114.04293 + 0.984016], [115.02694], True),  # deamidated N/D
    ],
)
def test_peptide_mass_agreement_does_not_require_sequence_identity(target, prediction, matched):
    assert mass_peptide_match(target, prediction) is matched
