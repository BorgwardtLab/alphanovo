"""Methods to evaluate peptide-spectrum predictions."""

import math

import pytest
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from loguru import logger
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)
from torchmetrics.functional.text import edit_distance

from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.mass_metrics import mass_peptide_match
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    MassAUC,
    MassER,
    MassMatchesPrecursor,
    MassPrecisionRecall,
    MassPrecisionRecallBatched,
    MassRecallAtFDR,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
    PrecursorMatchRate,
)

alphabet = Alphabet()

METRIC_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


@pytest.fixture
def terminated_mass_inputs(alphabet):
    residue = alphabet.tok_to_idx["A"]
    tail = alphabet.tok_to_idx["G"]
    predictions = torch.tensor([[residue, alphabet.eos_idx, tail], [alphabet.eos_idx, residue, tail]])
    targets = torch.tensor([[residue, alphabet.eos_idx, alphabet.padding_idx]] * 2)
    return predictions, targets


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ]
)
def precursor_match_device(request):
    return torch.device(request.param)


@pytest.fixture
def precursor_match_samples(alphabet, precursor_match_device):
    a, c, g = [alphabet.tok_to_idx[token] for token in "ACG"]
    tokens = torch.tensor(
        [
            [alphabet.cls_idx, a, g, alphabet.eos_idx, alphabet.padding_idx],
            [alphabet.cls_idx, alphabet.unk_idx, a, alphabet.eos_idx, alphabet.padding_idx],
            [alphabet.cls_idx, c, g, alphabet.eos_idx, alphabet.padding_idx],
        ],
        device=precursor_match_device,
    )
    charges = torch.tensor([1.0, 2.5, 3.0], dtype=torch.float64, device=precursor_match_device)
    return tokens, charges


@pytest.fixture(
    params=[
        ("ordinary", torch.float32, torch.long, (0, 1)),
        ("no_eos", torch.float64, torch.float64, (-1, 2)),
        ("post_eos", torch.float32, torch.float32, (0, 1)),
        ("padding", torch.float64, torch.long, (0, 0)),
        ("nan", torch.float64, torch.float64, (-2, 2)),
        ("empty", torch.float32, torch.long, (0, 1)),
        ("ordinary", torch.float64, torch.long, (2, 1)),
    ],
    ids=["float32", "fractional-charge", "post-eos", "framing", "nan-mz", "empty-sequences", "empty-isotope-range"],
)
def precursor_match_case(request, alphabet, precursor_match_samples):
    layout, mz_dtype, charge_dtype, isotope_range = request.param
    tokens, charges = precursor_match_samples
    tokens = tokens.clone()
    charges = charges.to(charge_dtype)
    if layout == "no_eos":
        tokens[tokens == alphabet.eos_idx] = alphabet.padding_idx
    elif layout == "post_eos":
        tokens[:, -1] = alphabet.vocab_size + 10
    elif layout == "padding":
        tokens[0].fill_(alphabet.padding_idx)
        tokens[1, 0] = alphabet.eos_idx
    elif layout == "empty":
        tokens = tokens[:, :0]
    mz = alphabet.calc_mass_batch_from_tokens(tokens, charges.long()).to(mz_dtype)
    mz = mz * torch.tensor([1.0, 1.000075, 0.9998], device=mz.device, dtype=mz.dtype)
    if layout == "nan":
        mz[2] = float("nan")
    if layout == "post_eos":
        mz, charges = mz.cpu(), charges.cpu()
    return tokens, mz, charges, isotope_range


def _legacy_precursor_match(alphabet, tokens, mz, charge, isotope_range, tolerance):
    # Scalar reference from MassMatchesPrecursor before vectorization:
    # https://github.com/MannLabs/alphanovo/blob/1363b54f1e8ebddfaa384ed075c6fd23ca2ceb72/alphanovo/utils/metrics.py#L1369-L1429
    if not tokens.numel():
        return False, [float("inf")] * len(range(isotope_range[0], isotope_range[1] + 1))
    theoretical = alphabet.get_sequence_mass(tokens, charge)
    errors = [
        abs(float((theoretical - (mz - isotope * MASS_ISOTOPE / charge)) / mz * 10**6))
        for isotope in range(isotope_range[0], isotope_range[1] + 1)
    ]
    return any(error < tolerance for error in errors), errors


@pytest.mark.parametrize(
    ("sequence", "mods", "mod_sites"),
    [
        ("PEPTIDB", "", ""),
        ("PEPTIDX", "", ""),
        ("PEPTIDE", "Succinyl@Any_N-term", "0"),
        ("PEPTIDE", "MassShift:+12.345@P", "1"),
    ],
)
def test_metric_encoding_rejects_unsupported_labels(batch_converter, sequence, mods, mod_sites):
    with pytest.raises(UnsupportedPeptideEncodingError, match="fixed vocabulary"):
        batch_converter({"sequence": [sequence], "mods": [mods], "mod_sites": [mod_sites]})


@pytest.mark.parametrize("match_mode", ["ppm", "window"])
def test_batchable_metrics_gate_window_match_rate(match_mode: str) -> None:
    metrics = get_batchable_metrics(
        "test",
        alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        precursor_match_mode=match_mode,
    )

    expected = match_mode == "window"
    assert ("test/match_rate_window" in metrics) is expected
    if expected:
        assert isinstance(metrics["test/match_rate_window"], PrecursorMatchRate)


def prepare_peptides(peptide_pairs):
    if isinstance(peptide_pairs[0][0], torch.Tensor):
        truth = torch.cat([p[0] for p in peptide_pairs])
        pred = torch.cat([p[1] for p in peptide_pairs])
    else:
        batch_converter = BatchConverter(alphabet)
        mods = [""] * len(peptide_pairs)
        _, truth = batch_converter({"sequence": [p[0] for p in peptide_pairs], "mods": mods, "mod_sites": mods})
        _, pred = batch_converter({"sequence": [p[1] for p in peptide_pairs], "mods": mods, "mod_sites": mods})

    truth, pred = pad_sequences(truth, pred)
    return truth, pred, peptide_pairs


def compute_metrics(truth, pred, metric_class, metric_kwargs=None):
    metric_class_instance = metric_class(**metric_kwargs)
    metric_class_instance.update(truth, pred)
    return metric_class_instance.compute()


def compute_amino_acid_metric_reference_sum_count(
    preds: torch.Tensor,
    targets: torch.Tensor,
    metric_class,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reference sum/count by averaging per-sequence metrics."""
    clean_preds = alphabet.remove_special_tokens(preds)
    clean_targets = alphabet.remove_special_tokens(targets)

    metric_values = []
    for pred, tgt in zip(clean_preds, clean_targets, strict=False):
        if pred.numel() == 0 or tgt.numel() == 0:
            continue

        pair_max_len = max(pred.shape[0], tgt.shape[0])
        pred_padded = alphabet.pad_to_length([pred], pair_max_len)[0]
        tgt_padded = alphabet.pad_to_length([tgt], pair_max_len)[0]

        metric = metric_class(
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ).to(pred_padded.device)
        metric_value = metric(pred_padded, tgt_padded)
        if torch.isfinite(metric_value):
            metric_values.append(metric_value)

    if len(metric_values) == 0:
        return torch.tensor(0.0), torch.tensor(0, dtype=torch.long)

    stacked_values = torch.stack(metric_values)
    return stacked_values.sum(), torch.tensor(stacked_values.numel(), dtype=torch.long)


def _sample_non_special_token(generator: torch.Generator) -> int:
    num_classes = len(alphabet.tokens)
    token = int(torch.randint(0, num_classes, (1,), generator=generator).item())
    while token in {alphabet.cls_idx, alphabet.eos_idx, alphabet.padding_idx}:
        token = int(torch.randint(0, num_classes, (1,), generator=generator).item())
    return token


def _apply_tricky_pattern_to_row(
    target_row: torch.Tensor,
    pred_row: torch.Tensor,
    pattern: int,
    generator: torch.Generator,
) -> None:
    seq_len = target_row.shape[0]

    if pattern == 0:
        # Empty after stripping special tokens.
        target_row.fill_(alphabet.padding_idx)
        pred_row.fill_(alphabet.padding_idx)
        target_row[0] = alphabet.cls_idx
        pred_row[0] = alphabet.cls_idx
        target_row[1] = alphabet.eos_idx
        pred_row[1] = alphabet.eos_idx
        return

    if pattern == 1:
        # One side empty, which the aggregation skips.
        target_row.fill_(alphabet.padding_idx)
        target_row[0] = alphabet.cls_idx
        target_row[1] = alphabet.eos_idx
        pred_row[1] = _sample_non_special_token(generator)
        pred_row[2] = alphabet.eos_idx
        return

    if pattern == 2:
        # Early EOS with garbage tail that must be ignored.
        eos_pos = int(torch.randint(1, seq_len - 1, (1,), generator=generator).item())
        target_row[eos_pos] = alphabet.eos_idx
        pred_row[eos_pos] = alphabet.eos_idx
        for tail_idx in range(eos_pos + 1, seq_len):
            target_row[tail_idx] = _sample_non_special_token(generator)
            pred_row[tail_idx] = _sample_non_special_token(generator)
        return

    if pattern == 3:
        # Missing EOS entirely; trim logic should keep tokens until sequence end.
        target_row[target_row == alphabet.eos_idx] = _sample_non_special_token(generator)
        pred_row[pred_row == alphabet.eos_idx] = _sample_non_special_token(generator)
        return

    if pattern == 4:
        # Heavy padding / unequal effective lengths.
        target_cut = int(torch.randint(2, seq_len - 1, (1,), generator=generator).item())
        pred_cut = int(torch.randint(2, seq_len - 1, (1,), generator=generator).item())
        target_row[target_cut:] = alphabet.padding_idx
        pred_row[pred_cut:] = alphabet.padding_idx
        target_row[target_cut - 1] = alphabet.eos_idx
        pred_row[pred_cut - 1] = alphabet.eos_idx
        return

    # Exact match row mixed into each batch.
    pred_row.copy_(target_row)


def generate_amino_acid_metric_edge_case_batches(
    num_cases: int,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate randomized edge-case batches for AminoAcidMetric regression tests.

    Parameters
    ----------
    num_cases : int
        Number of random batches to generate.
    seed : int, default=42
        Seed for deterministic batch generation.

    Returns
    -------
    list[tuple[torch.Tensor, torch.Tensor]]
        List of ``(targets, preds)`` batches. Each batch mixes row-level patterns
        that stress token cleanup and sequence alignment logic:

        - row becomes empty after removing special tokens
        - one side empty while the other has content
        - early ``EOS`` with garbage tail
        - missing ``EOS`` entirely
        - uneven effective lengths with heavy padding
        - exact match rows
    """
    generator = torch.Generator().manual_seed(seed)
    num_classes = len(alphabet.tokens)
    cases: list[tuple[torch.Tensor, torch.Tensor]] = []

    for case_idx in range(num_cases):
        batch_size = int(torch.randint(2, 7, (1,), generator=generator).item())
        seq_len = int(torch.randint(6, 18, (1,), generator=generator).item())
        targets = torch.randint(0, num_classes, (batch_size, seq_len), generator=generator)
        preds = torch.randint(0, num_classes, (batch_size, seq_len), generator=generator)

        targets[:, 0] = alphabet.cls_idx
        preds[:, 0] = alphabet.cls_idx

        for row_idx in range(batch_size):
            pattern = (case_idx + row_idx) % 6
            _apply_tricky_pattern_to_row(targets[row_idx], preds[row_idx], pattern, generator)

        cases.append((targets, preds))

    return cases


@pytest.mark.parametrize(
    ("peptides_fixture", "result"),
    [
        ("exact_match_peptides", 1.0),
        ("different_order_peptides", 0.0),
        ("substring_peptides", 0.0),
        ("similar_peptides", 0.0),
        ("different_counts_peptides", 0.0),
        ("completely_different_peptides", 0.0),
        ("corrupted_predicted_peptides", 1.0),
        ("addition_of_repeating_substrings", 0.0),
        ("exact_match_peptides_single_sequence", 1.0),
        ("different_order_peptides_single_sequence", 0.0),
        ("substring_peptides_single_sequence", 0.0),
        ("similar_peptides_single_sequence", 0.0),
        ("different_counts_peptides_single_sequence", 0.0),
        ("completely_different_peptides_single_sequence", 0.0),
        ("corrupted_predicted_peptides_single_sequence", 1.0),
        ("mismatching_peptide_from_model", 0.0),
        ("equivalent_peptides_masses", 3 / 5),
        ("empty_peptides", 0.3333),
    ],
)
def test_peptide_recovery(request, peptides_fixture, result) -> None:
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))
    recovery_score = compute_metrics(
        truth,
        pred,
        PeptideRecovery,
        metric_kwargs={"alphabet": alphabet},
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Recovery score: {recovery_score}")

    assert recovery_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    ("peptides_fixture", "result"),
    [
        ("exact_match_peptides", 0.0),
        ("different_order_peptides", 5.0),
        ("substring_peptides", 3.0),
        ("similar_peptides", 1.0),
        ("different_counts_peptides", 1.0),
        ("completely_different_peptides", 6.5),
        ("corrupted_predicted_peptides", 0.0),
        ("addition_of_repeating_substrings", 3.5),
        ("exact_match_peptides_single_sequence", 0.0),
        ("different_order_peptides_single_sequence", 6.0),
        ("substring_peptides_single_sequence", 3.0),
        ("similar_peptides_single_sequence", 1.0),
        ("different_counts_peptides_single_sequence", 1.0),
        ("completely_different_peptides_single_sequence", 7.0),
        ("corrupted_predicted_peptides_single_sequence", 0.0),
        ("equivalent_peptides_masses", 2 / 5),
        ("empty_peptides", 4.6667),
    ],
)
def test_peptide_levenshtein(request, peptides_fixture, result) -> None:
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))

    levenshtein_score = compute_metrics(
        truth,
        pred,
        PeptideLevenshtein,
        metric_kwargs={"alphabet": alphabet},
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Levenshtein score: {levenshtein_score}")
    assert levenshtein_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    ("peptides_fixture", "result"),
    [
        ("exact_match_peptides", 1.0),
        ("different_order_peptides", 1.0),
        ("substring_peptides", 0.8000),
        ("similar_peptides", 0.7667),
        ("different_counts_peptides", 1.0),
        ("completely_different_peptides", 0.0),
        ("corrupted_predicted_peptides", 1.0),
        ("addition_of_repeating_substrings", 0.9167),
        ("exact_match_peptides_single_sequence", 1.0),
        ("different_order_peptides_single_sequence", 1.0),
        ("substring_peptides_single_sequence", 0.6000),
        ("similar_peptides_single_sequence", 0.6667),
        ("different_counts_peptides_single_sequence", 1.0),
        ("completely_different_peptides_single_sequence", 0.0),
        ("corrupted_predicted_peptides_single_sequence", 1.0),
        ("mismatching_peptide_from_model", 0.6364),
        ("equivalent_peptides_masses", 13 / 15),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard(request, peptides_fixture, result) -> None:
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))
    jaccard_score = compute_metrics(
        truth,
        pred,
        PeptideJaccard,
        metric_kwargs={"alphabet": alphabet},
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Jaccard score: {jaccard_score}")
    assert jaccard_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    ("peptides_fixture", "result"),
    [
        ("exact_match_peptides", 1.0),
        ("different_order_peptides", 1.0),
        ("substring_peptides", 0.7000),
        ("similar_peptides", 0.9048),
        ("different_counts_peptides", 0.8667),
        ("completely_different_peptides", 0.0),
        ("corrupted_predicted_peptides", 1.0),
        ("addition_of_repeating_substrings", 0.6667),
        ("exact_match_peptides_single_sequence", 1.0),
        ("different_order_peptides_single_sequence", 1.0),
        ("substring_peptides_single_sequence", 1.0),
        ("similar_peptides_single_sequence", 0.8571),
        ("different_counts_peptides_single_sequence", 0.8750),
        ("completely_different_peptides_single_sequence", 0.0),
        ("corrupted_predicted_peptides_single_sequence", 1.0),
        ("mismatching_peptide_from_model", 0.6923),
        ("equivalent_peptides_masses", 33 / 35),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard_count(request, peptides_fixture, result) -> None:
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))

    jaccard_count_score = compute_metrics(
        truth,
        pred,
        PeptideJaccardCount,
        metric_kwargs={
            "alphabet": alphabet,
        },
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Jaccard count score: {jaccard_count_score}")
    assert jaccard_count_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    ("peptides_fixture", "result"),
    [
        ("exact_match_peptides", 1.0),
        ("different_order_peptides", 0.1667),
        ("substring_peptides", 0.7679),
        ("similar_peptides", 0.6190),
        ("different_counts_peptides", 0.6161),
        ("completely_different_peptides", 0.0),
        ("corrupted_predicted_peptides", 1.0),
        ("addition_of_repeating_substrings", 0.6682),
        ("exact_match_peptides_single_sequence", 1.0),
        ("different_order_peptides_single_sequence", 0.0),
        ("substring_peptides_single_sequence", 1.0),
        ("similar_peptides_single_sequence", 0.8571),
        ("different_counts_peptides_single_sequence", 0.3750),
        ("completely_different_peptides_single_sequence", 0.0),
        ("corrupted_predicted_peptides_single_sequence", 1.0),
        ("mismatching_peptide_from_model", 0.5385),
        ("equivalent_peptides_masses", 33 / 35),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_f1_score(request, peptides_fixture, result) -> None:
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))
    f1_score = compute_metrics(truth, pred, AminoAcidMetric, metric_kwargs={"alphabet": alphabet})

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"F1 score: {f1_score}")
    assert f1_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    "peptides_fixture", ["different_counts_peptides", "equivalent_peptides_masses", "empty_peptides"]
)
def test_amino_acid_metric_aggregation_matches_reference(request, peptides_fixture) -> None:
    """AminoAcidMetric sum/count should match manual per-sequence aggregation."""
    truth, pred, _ = prepare_peptides(request.getfixturevalue(peptides_fixture))
    metric = AminoAcidMetric(alphabet)
    metric.update(truth, pred)

    expected_sum, expected_count = compute_amino_acid_metric_reference_sum_count(truth, pred, MulticlassF1Score)
    expected_value = expected_sum / expected_count.float() if expected_count > 0 else torch.tensor(0.0)

    assert metric.metric_sum.item() == pytest.approx(expected_sum.item(), abs=1e-6)
    assert metric.metric_count.item() == expected_count.item()
    assert metric.compute().item() == pytest.approx(expected_value.item(), abs=1e-6)


def test_amino_acid_metric_aggregation_across_multiple_updates_matches_single_update(request) -> None:
    """Splitting updates across batches should preserve aggregate sum/count."""
    truth, pred, _ = prepare_peptides(request.getfixturevalue("equivalent_peptides_masses"))

    metric_single_update = AminoAcidMetric(alphabet)
    metric_single_update.update(truth, pred)

    metric_split_update = AminoAcidMetric(alphabet)
    split_idx = truth.shape[0] // 2
    metric_split_update.update(truth[:split_idx], pred[:split_idx])
    metric_split_update.update(truth[split_idx:], pred[split_idx:])

    assert metric_split_update.metric_sum.item() == pytest.approx(metric_single_update.metric_sum.item(), abs=1e-6)
    assert metric_split_update.metric_count.item() == metric_single_update.metric_count.item()
    assert metric_split_update.compute().item() == pytest.approx(metric_single_update.compute().item(), abs=1e-6)


@pytest.mark.parametrize("metric_class", [MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall])
@pytest.mark.parametrize("device", METRIC_DEVICES)
def test_amino_acid_metric_aggregation_matches_torchmetrics_on_generated_edge_case_batches(
    metric_class, device
) -> None:
    """Each torchmetrics micro average, applied per pair, is an oracle on tricky edge cases."""
    metric = AminoAcidMetric(alphabet).to(device)

    expected_sum = torch.tensor(0.0, device=device)
    expected_count = torch.tensor(0, dtype=torch.long, device=device)

    for target_batch, pred_batch in generate_amino_acid_metric_edge_case_batches(num_cases=8):
        targets, preds = target_batch.to(device), pred_batch.to(device)
        metric.update(targets, preds)
        case_sum, case_count = compute_amino_acid_metric_reference_sum_count(targets, preds, metric_class)
        expected_sum += case_sum
        expected_count += case_count

    expected_value = expected_sum / expected_count.float() if expected_count > 0 else torch.tensor(0.0)
    assert metric.metric_sum.item() == pytest.approx(expected_sum.item(), abs=1e-6)
    assert metric.metric_count.item() == expected_count.item()
    assert metric.compute().item() == pytest.approx(expected_value.item(), abs=1e-6)


def test_amino_acid_metric_validates_scored_residues() -> None:
    metric = AminoAcidMetric(alphabet)
    invalid = len(alphabet.tokens)
    metric.update(
        [torch.tensor([invalid]), torch.tensor([4, alphabet.eos_idx, invalid])],
        [torch.empty(0, dtype=torch.long), torch.tensor([4])],
    )
    assert metric.metric_count.item() == 1
    assert metric.compute().item() == 1.0
    with pytest.raises(RuntimeError, match="class indices"):
        metric.update(torch.tensor([[invalid]]), torch.tensor([[4]]))


@pytest.mark.parametrize(
    "metric_class",
    [
        PeptideRecovery,
        PeptideLevenshtein,
        PeptideJaccard,
        PeptideJaccardCount,
        AminoAcidMetric,
    ],
)
def test_metric_reset(request, metric_class) -> None:
    """Test that metrics give different results for different peptide sets."""
    # Get two different sets of peptide pairs
    truth1, pred1, _ = prepare_peptides(request.getfixturevalue("exact_match_peptides"))
    truth2, pred2, _ = prepare_peptides(request.getfixturevalue("completely_different_peptides"))

    metric = metric_class(alphabet=alphabet)

    metric.update(truth1, pred1)
    result1 = metric.compute()

    metric.reset()
    metric.update(truth2, pred2)
    result2 = metric.compute()

    metric.reset()
    metric.update(truth1, pred1)
    result3 = metric.compute()

    metric.reset()
    metric.update(truth2, pred2)
    result4 = metric.compute()

    logger.info(f"Metric class: {metric_class.__name__}")
    logger.info(f"Result for exact_match_peptides: {result1}")
    logger.info(f"Result for completely_different_peptides: {result2}")

    assert result1 != result2
    assert result1 == result3
    assert result2 == result4


def pad_sequences(truth, pred):
    if truth.dim() == 1:
        truth = truth.unsqueeze(0)
    if pred.dim() == 1:
        pred = pred.unsqueeze(0)

    max_len = max(truth.size(1), pred.size(1))
    if truth.size(1) < max_len:
        padding = torch.full(
            (truth.size(0), max_len - truth.size(1)),
            alphabet.padding_idx,
            dtype=truth.dtype,
        )
        truth = torch.cat([truth, padding], dim=1)
    if pred.size(1) < max_len:
        padding = torch.full(
            (pred.size(0), max_len - pred.size(1)),
            alphabet.padding_idx,
            dtype=pred.dtype,
        )
        pred = torch.cat([pred, padding], dim=1)
    return truth, pred


def prepare_mass_peptides(data_fixture, request):
    """Prepare peptides with additional mass-related data."""
    data = request.getfixturevalue(data_fixture)

    if isinstance(data, list) and len(data) > 0:
        if isinstance(data[0], tuple) and len(data[0]) == 2:
            peptide_pairs = [item[0] for item in data]
            confidences = [item[1] for item in data]
            truth, pred, _ = prepare_peptides(peptide_pairs)

            return truth, pred, torch.tensor(confidences), None, None, data

        if isinstance(data[0], dict):
            truth, pred, _ = prepare_peptides([(item["truth"], item["pred"]) for item in data])

            confidences = torch.tensor([item.get("confidence", 0.5) for item in data])
            precursor_mzs = torch.tensor([item["precursor_mz"] for item in data])
            precursor_charges = torch.tensor([item["precursor_charge"] for item in data])

            return (
                truth,
                pred,
                confidences,
                precursor_mzs,
                precursor_charges,
                data,
            )

    raise ValueError(f"Unexpected data format in fixture: {data_fixture}")


def compute_mass_metrics(
    truth,
    pred,
    metric_class,
    confidences=None,
    precursor_mzs=None,
    precursor_charges=None,
    **metric_kwargs,
):
    """Unified function to compute mass metrics based on whether they're batchable or not."""
    metric = metric_class(alphabet=alphabet, **metric_kwargs)

    # Check if metric is batchable and handle accordingly
    if not metric.is_batchable:
        return metric.compute_unbatched(
            preds=pred,
            targets=truth,
            prec_mz=precursor_mzs,
            prec_charge=precursor_charges,
            conf=confidences,
        )
    # Use update/compute pattern for batchable metrics
    metric.update(
        preds=pred,
        targets=truth,
        prec_mz=precursor_mzs,
        prec_charge=precursor_charges,
        conf=confidences,
    )
    return metric.compute()


@pytest.mark.parametrize(
    ("data_fixture", "expected_range"),
    [("peptides_with_confidence_single", (0.0, 0.1))],
)
def test_mass_er(request, data_fixture, expected_range) -> None:
    """Test MassER metric (amino acid error rate)."""
    truth, pred, _confidences, _, _, data = prepare_mass_peptides(data_fixture, request)

    er_score = compute_mass_metrics(truth, pred, MassER)

    logger.info(f"Data: {data}")
    logger.info(f"Error rate: {er_score}")

    assert expected_range[0] <= er_score <= expected_range[1]


def test_mass_er_empty_sequences(request) -> None:
    """Test MassER with empty sequences."""
    truth, pred, _confidences, _precursor_mzs, _precursor_charges, _data = prepare_mass_peptides(
        "empty_peptides_with_mass_data", request
    )

    # MassER should handle empty sequences gracefully
    er_score = compute_mass_metrics(truth, pred, MassER)
    logger.info(f"Error rate for empty sequences: {er_score}")

    assert er_score == pytest.approx(2 / 3, abs=1e-4)


def test_mass_er_equivalent_peptides(request) -> None:
    truth, pred, _ = prepare_peptides(request.getfixturevalue("equivalent_peptides_masses"))

    assert compute_mass_metrics(truth, pred, MassER) == 0.0


def test_mass_er_reset(request) -> None:
    """Test that MassER metric resets properly."""
    truth1, pred1, _, _, _, _ = prepare_mass_peptides("peptides_with_confidence_single", request)
    truth2, pred2, _, _, _, _ = prepare_mass_peptides("peptides_with_confidence", request)

    metric = MassER(alphabet=alphabet)

    # First computation
    metric.update(truth1, pred1)
    result1 = metric.compute()

    # Reset and second computation
    metric.reset()
    metric.update(truth2, pred2)
    result2 = metric.compute()

    # Reset and repeat first computation
    metric.reset()
    metric.update(truth1, pred1)
    result3 = metric.compute()

    assert result1 == result3  # Should be reproducible
    logger.info(f"Reset test - Result 1: {result1}, Result 2: {result2}, Result 3: {result3}")


class TestMassAUC:
    """Tests for MassAUC metric (area under precision-recall curve)."""

    def test_mass_auc(self, request) -> None:
        truth, pred, confidences, _, _, _data = prepare_mass_peptides("peptides_with_confidence", request)

        auc_score = compute_mass_metrics(truth, pred, MassAUC, confidences=confidences)

        assert auc_score == pytest.approx(0.2, abs=1e-4)

    def test_mass_auc_is_undefined_without_ranked_confidence(self, request) -> None:
        truth, pred, confidences, *_ = prepare_mass_peptides("peptides_with_confidence", request)
        confidence = torch.full_like(confidences, torch.nan)

        score = MassAUC(alphabet).compute_unbatched(pred, truth, conf=confidence)

        assert torch.isnan(torch.as_tensor(score))

    def test_curve_requires_labeled_residues(self) -> None:
        empty = torch.full((3, 1), alphabet.padding_idx)
        with pytest.raises(ZeroDivisionError, match="target amino acids"):
            MassAUC(alphabet).calc_auc(empty, empty, torch.ones(3))

    def test_missing_confidences_cannot_broadcast(self) -> None:
        tokens = torch.tensor([[4], [5], [6]])
        with pytest.raises(IndexError, match="confidence scores"):
            MassAUC(alphabet).calc_auc(tokens, tokens, torch.ones(1))

    def test_extra_scores_contribute_thresholds(self) -> None:
        tokens = torch.tensor([[4], [5], [6]])
        scores = torch.tensor([0.1, 0.4, 0.2, 0.6])
        metric = MassAUC(alphabet)
        recall, precision = metric._get_pr_curve(tokens, tokens, scores, N=4)
        assert recall == [1.0, 2 / 3, 1 / 3, 0.0, 0.0]
        assert precision == [1.0] * 5

    def test_unknown_prediction_token_precedes_empty_target_denominator(self) -> None:
        targets = torch.full((3, 1), alphabet.padding_idx)
        predictions = torch.tensor([[4], [5], [alphabet.vocab_size]])
        with pytest.raises(KeyError):
            MassAUC(alphabet).calc_auc(targets, predictions, torch.tensor([0.8, 0.9, float("nan")]))

    @pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
    def test_curve_matches_independent_thresholds(self, dtype) -> None:
        pad = alphabet.padding_idx
        predictions = torch.tensor([[4, 5], [5, 4], [4, 5], [pad, pad], [4, 4], [pad, pad]])
        targets = torch.tensor([[4, 5], [4, 5], [5, 4], [4, 5], [4, 4], [pad, pad]])
        scores = torch.tensor([0.5, 0.5, 0.0, float("inf"), float("nan"), float("-inf")], dtype=dtype)
        metric = MassAUC(alphabet)
        recall, precision = metric._get_pr_curve(targets, predictions, scores, N=5)
        # The duplicated median cutoff includes both tied predictions. Empty predictions
        # contribute to the recall denominator and do not enter the precision denominator.
        thresholds = [-float("inf"), 0.0, 0.5, 0.5, float("inf"), float("inf")]
        for r, p, threshold in zip(recall, precision, thresholds, strict=True):
            _, _, expected_r, expected_p = metric._compute_precision_recall(
                targets, predictions, scores.double(), threshold
            )
            assert (r, p) == (expected_r, expected_p)


class TestMassPeptideMatch:
    """Tests for the shared NOVOR peptide-correctness primitive."""

    def test_q_and_k_match_within_default_tolerance(self) -> None:
        """Q/K substitutions are peptide-correct under NOVOR mass tolerance."""
        q_mass = alphabet.idx_to_mass[alphabet.tok_to_idx["Q"]]
        k_mass = alphabet.idx_to_mass[alphabet.tok_to_idx["K"]]

        assert mass_peptide_match([q_mass], [k_mass])
        assert not mass_peptide_match([q_mass], [k_mass], ind_mass_threshold=0.01)

    def test_empty_and_unequal_length_peptides_do_not_match(self) -> None:
        """Peptide correctness requires two non-empty, equally long sequences."""
        assert not mass_peptide_match([], [])
        assert not mass_peptide_match([100.0], [100.0, 200.0])


class TestMassPrecisionRecall:
    """Tests for MassPrecisionRecall metric."""

    def test_unknown_emission_counts_as_error_without_changing_model_masses(self) -> None:
        residue = alphabet.tok_to_idx["A"]
        targets = torch.tensor([[residue, alphabet.eos_idx]] * 3)
        predictions = torch.tensor(
            [
                [residue, alphabet.eos_idx],
                [alphabet.unk_idx, alphabet.eos_idx],
                [alphabet.eos_idx, alphabet.padding_idx],
            ]
        )
        masses_before = alphabet.token_masses.clone()
        expected = {"aa_prec": 0.5, "aa_recall": 1 / 3, "pep_recall": 1 / 3, "pep_precision": 0.5}

        unbatched = MassPrecisionRecall(alphabet).compute_unbatched(predictions, targets)
        batched = MassPrecisionRecallBatched(alphabet)
        batched.update(predictions[:1], targets[:1])
        batched.update(predictions[1:], targets[1:])
        batched_result = batched.compute()

        for name, value in expected.items():
            assert unbatched[name] == pytest.approx(value)
            assert float(batched_result[name]) == pytest.approx(value)
        assert alphabet.idx_to_mass[alphabet.unk_idx] == 0.0
        assert torch.equal(alphabet.token_masses, masses_before)
        assert torch.isfinite(alphabet.token_masses).all()

    @pytest.mark.parametrize(
        "data_fixture",
        [
            "peptides_with_confidence",
            "peptides_with_confidence_single",
            "peptides_with_confidence_masses",
        ],
    )
    def test_mass_precision_recall(self, request, data_fixture) -> None:
        truth, pred, confidences, _, _, data = prepare_mass_peptides(data_fixture, request)

        result = compute_mass_metrics(
            truth,
            pred,
            MassPrecisionRecall,
            confidences=confidences,
        )

        logger.info(f"Data: {data}")
        logger.info(f"Precision/Recall result: {result}")

        assert "aa_prec" in result
        assert "aa_recall" in result
        assert "pep_recall" in result
        assert "pep_precision" in result

        # All values should be between 0 and 1
        for key, value in result.items():
            assert 0.0 <= value <= 1.0, f"{key} value {value} not in [0,1]"

    def test_pep_recall_without_confidence_matches_batched(self, request) -> None:
        """Unbatched pep_recall must compute (and match the batched variant) when conf is None.

        Competitor loaders (InstaNovo family) can yield ``conf=None``. The
        canonical unbatched ``MassPrecisionRecall`` must still report
        precision/recall rather than raising, because the leaderboard reads the
        unbatched ``pep_recall``. Every prediction is counted regardless of
        confidence, so the result is identical to
        ``MassPrecisionRecallBatched``.
        """
        truth, pred, _confidences, _, _, _ = prepare_mass_peptides("peptides_with_confidence", request)

        unbatched = compute_mass_metrics(truth, pred, MassPrecisionRecall, confidences=None)
        batched = compute_mass_metrics(truth, pred, MassPrecisionRecallBatched, confidences=None)

        for key in ("aa_prec", "aa_recall", "pep_recall", "pep_precision"):
            assert key in unbatched
            assert float(unbatched[key]) == pytest.approx(float(batched[key]))


class TestMassMatchesPrecursor:
    """Tests for MassMatchesPrecursor metric."""

    def test_batch_and_scalar_match_legacy_arithmetic(self, alphabet, precursor_match_case):
        tokens, mz, charges, isotope_range = precursor_match_case
        metric = MassMatchesPrecursor(alphabet, isotope_error_range=list(isotope_range))
        reference = [
            _legacy_precursor_match(
                alphabet, peptide, measured.item(), charge.item(), isotope_range, metric.match_tolerance
            )
            for peptide, measured, charge in zip(tokens, mz, charges, strict=True)
        ]
        matches, errors = metric.batched_matches_precursor(tokens, mz, charges)
        expected_matches = torch.tensor([item[0] for item in reference], device=tokens.device)
        expected_errors = torch.tensor([item[1] for item in reference], device=tokens.device)
        torch.testing.assert_close(matches, expected_matches, rtol=0, atol=0)
        torch.testing.assert_close(errors, expected_errors, rtol=0, atol=0, equal_nan=True)
        assert matches.device == tokens.device
        assert errors.device == tokens.device
        assert matches.dtype == torch.bool
        assert errors.dtype == torch.get_default_dtype()
        for index, peptide in enumerate(tokens):
            matched, scalar_errors = metric.matches_precursor(peptide, mz[index].item(), charges[index].item())
            assert matched == reference[index][0]
            assert all(isinstance(error, float) for error in scalar_errors)
            torch.testing.assert_close(
                torch.tensor(scalar_errors, dtype=torch.float64),
                torch.tensor(reference[index][1], dtype=torch.float64),
                rtol=0,
                atol=0,
                equal_nan=True,
            )

    @pytest.mark.parametrize("tolerance_direction", [-1, 0, 1])
    def test_match_tolerance_is_strict_before_error_cast(self, alphabet, precursor_match_samples, tolerance_direction):
        tokens, charges = precursor_match_samples
        tokens, charges = tokens[:1], charges[:1]
        theoretical = alphabet.get_sequence_mass(tokens[0], charges[0].item())
        mz = torch.tensor([theoretical / (1 + 50.00000001 / 10**6)], device=tokens.device, dtype=torch.float64)
        _, errors_expected = _legacy_precursor_match(alphabet, tokens[0], mz.item(), charges.item(), (0, 0), 50)
        tolerance = errors_expected[0]
        if tolerance_direction:
            tolerance = math.nextafter(tolerance, math.inf if tolerance_direction > 0 else 0.0)
        metric = MassMatchesPrecursor(alphabet, match_tolerance=tolerance, isotope_error_range=[0, 0])
        matches, _ = metric.batched_matches_precursor(tokens, mz, charges)
        assert matches.item() == (tolerance_direction > 0)
        assert metric.matches_precursor(tokens[0], mz.item(), charges.item())[0] == (tolerance_direction > 0)

    @pytest.mark.parametrize("dtype_default", [torch.float32, torch.float64])
    def test_batch_errors_follow_default_float_dtype(self, alphabet, precursor_match_samples, dtype_default):
        tokens, charges = precursor_match_samples
        mz = alphabet.calc_mass_batch_from_tokens(tokens, charges.long()).double()
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype_default)
            metric = MassMatchesPrecursor(alphabet)
            matches, errors = metric.batched_matches_precursor(tokens, mz, charges)
            reference = [
                _legacy_precursor_match(
                    alphabet, peptide, measured.item(), charge.item(), (0, 1), metric.match_tolerance
                )
                for peptide, measured, charge in zip(tokens, mz, charges, strict=True)
            ]
            torch.testing.assert_close(
                matches, torch.tensor([item[0] for item in reference], device=tokens.device), rtol=0, atol=0
            )
            torch.testing.assert_close(
                errors, torch.tensor([item[1] for item in reference], device=tokens.device), rtol=0, atol=0
            )
            assert errors.dtype == dtype_default
        finally:
            torch.set_default_dtype(previous)

    def test_empty_batch_retains_matrix_shape(self, alphabet, precursor_match_device):
        metric = MassMatchesPrecursor(alphabet)
        tokens = torch.empty((0, 5), dtype=torch.long, device=precursor_match_device)
        precursor = torch.empty(0, device=precursor_match_device)
        matches, errors = metric.batched_matches_precursor(tokens, precursor, precursor)
        assert matches.shape == (0,)
        assert errors.shape == (0, 2)
        assert matches.dtype == torch.bool
        assert errors.dtype == torch.get_default_dtype()
        assert matches.device == errors.device == tokens.device

    def test_update_accumulates_reference_errors_on_input_device(self, alphabet, precursor_match_samples):
        tokens, charges = precursor_match_samples
        mz = alphabet.calc_mass_batch_from_tokens(tokens, charges.long()).double()
        mz = mz * torch.tensor([1.0, 1.000075, 0.9998], dtype=mz.dtype, device=mz.device)
        metric = MassMatchesPrecursor(alphabet, max_len=tokens.shape[1]).to(tokens.device)
        reference = [
            _legacy_precursor_match(alphabet, peptide, measured.item(), charge.item(), (0, 1), metric.match_tolerance)
            for peptide, measured, charge in zip(tokens, mz, charges, strict=True)
        ]
        metric.update(tokens, tokens, prec_mz=mz, prec_charge=charges)
        result = metric.compute()
        matches = torch.tensor([item[0] for item in reference], device=tokens.device)
        errors = torch.tensor([item[1] for item in reference], device=tokens.device)
        for population in ("truth", "preds"):
            torch.testing.assert_close(
                result[f"matches_{population}"], matches.sum().float() / len(tokens), rtol=0, atol=0
            )
            for isotope in range(2):
                actual = result[f"delta_mass_ppm_{population}_isotope_{isotope}"]
                torch.testing.assert_close(actual, errors[:, isotope].sum() / len(tokens), rtol=0, atol=0)
                assert actual.device == tokens.device

    def test_mass_matches_precursor_ignores_post_eos_residues(self, alphabet, terminated_mass_inputs) -> None:
        predictions, targets = terminated_mass_inputs
        precursor_mz = alphabet.get_sequence_mass(targets[0], charge=2)
        metric = MassMatchesPrecursor(alphabet)

        matched, errors = metric.matches_precursor(predictions[0], precursor_mz, prec_charge=2)
        assert matched
        assert errors[0] == 0.0

        metric.update(predictions, targets, prec_mz=torch.full((2,), precursor_mz), prec_charge=torch.full((2,), 2))
        result = metric.compute()
        assert result["matches_truth"] == 1.0
        assert result["matches_preds"] == 0.5

    @pytest.mark.parametrize(
        "data_fixture",
        [
            "peptides_with_precursor_info",
            "peptides_with_precursor_info_single",
        ],
    )
    def test_mass_matches_precursor(self, request, data_fixture) -> None:
        truth, pred, _, precursor_mzs, precursor_charges, data = prepare_mass_peptides(data_fixture, request)

        result = compute_mass_metrics(
            truth,
            pred,
            MassMatchesPrecursor,
            precursor_mzs=precursor_mzs,
            precursor_charges=precursor_charges,
        )

        logger.info(f"Data: {data}")
        logger.info(f"Precursor matches result: {result}")

        expected_keys = [
            "matches_truth",
            "matches_preds",
            "delta_mass_ppm_truth_isotope_0",
            "delta_mass_ppm_truth_isotope_1",
            "delta_mass_ppm_preds_isotope_0",
            "delta_mass_ppm_preds_isotope_1",
        ]

        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

        # Match rates should be between 0 and 1
        assert 0.0 <= result["matches_truth"] <= 1.0
        assert 0.0 <= result["matches_preds"] <= 1.0

    def test_mass_matches_precursor_empty(self, request) -> None:
        """Test MassMatchesPrecursor with empty sequences."""
        truth, pred, _, precursor_mzs, precursor_charges, _data = prepare_mass_peptides(
            "empty_peptides_with_mass_data", request
        )

        result = compute_mass_metrics(
            truth,
            pred,
            MassMatchesPrecursor,
            precursor_mzs=precursor_mzs,
            precursor_charges=precursor_charges,
        )

        logger.info(f"Precursor matches result for empty sequences: {result}")

        # Should handle empty sequences gracefully
        for key in ["matches_truth", "matches_preds"]:
            assert 0.0 <= result[key] <= 1.0

    @pytest.mark.parametrize(("mz", "charge"), [(0.0, 2), (450.0, 0)])
    def test_scalar_precursor_requires_nonzero_divisors(self, mz, charge) -> None:
        with pytest.raises(ZeroDivisionError):
            MassMatchesPrecursor(alphabet).matches_precursor(torch.tensor([4]), mz, charge)

    @pytest.mark.parametrize("length", [0, 3, 100])
    @pytest.mark.parametrize(
        "device",
        [
            *METRIC_DEVICES,
            pytest.param(
                "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
            ),
        ],
    )
    def test_batched_errors_match_single_precursor_formula(self, length, device) -> None:
        generator = torch.Generator().manual_seed(16)
        sequences = torch.randint(4, alphabet.vocab_size, (32, length), generator=generator).to(device)
        charges = torch.randint(1, 5, (len(sequences),), generator=generator).to(device)
        theoretical = torch.cat(
            [
                alphabet.calc_mass_batch_from_tokens(seq.unsqueeze(0), z.unsqueeze(0))
                for seq, z in zip(sequences, charges, strict=True)
            ]
        )
        observed = theoretical.cpu().double() / (1 + 50e-6)
        observed[::2] *= 1 + torch.finfo(torch.float64).eps
        observed[1::2] *= 1 - torch.finfo(torch.float64).eps
        observed = observed.to(device=device, dtype=torch.float32 if device == "mps" else torch.float64)
        metric = MassMatchesPrecursor(alphabet, isotope_error_range=[-1, 2], match_tolerance=50.0)
        matched, errors = metric.batched_matches_precursor(sequences, observed, charges)
        expected = [
            [
                abs((mz - (measured - isotope * MASS_ISOTOPE / charge)) / measured * 1e6) if length else float("inf")
                for isotope in range(-1, 3)
            ]
            for mz, measured, charge in zip(theoretical.tolist(), observed.tolist(), charges.tolist(), strict=True)
        ]
        expected_matches = [any(error < metric.match_tolerance for error in row) for row in expected]
        torch.testing.assert_close(matched, torch.tensor(expected_matches, device=device))
        torch.testing.assert_close(errors, torch.tensor(expected, device=device), rtol=0, atol=0)


class TestMassMetricsReset:
    """Test that all mass metrics reset properly."""

    @pytest.mark.parametrize(
        "metric_class",
        [
            MassER,
            MassPrecisionRecall,
            MassMatchesPrecursor,
        ],
    )
    def test_mass_metric_reset(self, request, metric_class) -> None:
        """Test that mass metrics give different results for different datasets and reset properly."""
        # Use appropriate datasets based on metric requirements
        if metric_class == MassMatchesPrecursor:
            # MassMatchesPrecursor requires precursor data
            fixture1 = "peptides_with_precursor_info_single"
            fixture2 = "peptides_with_precursor_info"
        else:
            # Other metrics can use confidence-based data
            fixture1 = "peptides_with_confidence_single"
            fixture2 = "peptides_with_confidence"

        # Get two different datasets
        truth1, pred1, conf1, mz1, charge1, _ = prepare_mass_peptides(fixture1, request)
        truth2, pred2, conf2, mz2, charge2, _ = prepare_mass_peptides(fixture2, request)

        # Create metric instance
        metric = metric_class(alphabet=alphabet)

        # Check if metric is batchable and handle accordingly
        if not metric.is_batchable:
            # For non-batchable metrics, call compute directly
            result1 = metric.compute_unbatched(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
            result2 = metric.compute_unbatched(truth2, pred2, prec_mz=mz2, prec_charge=charge2, conf=conf2)
            result3 = metric.compute_unbatched(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
        else:
            # For batchable metrics, use update/compute pattern
            # First computation
            metric.update(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
            result1 = metric.compute()

            # Reset and second computation
            metric.reset()
            metric.update(truth2, pred2, prec_mz=mz2, prec_charge=charge2, conf=conf2)
            result2 = metric.compute()

            # Reset and repeat first computation
            metric.reset()
            metric.update(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
            result3 = metric.compute()

        logger.info(f"Metric class: {metric_class.__name__}")
        logger.info(f"Result 1: {result1}")
        logger.info(f"Result 2: {result2}")
        logger.info(f"Result 3: {result3}")

        # Results should be reproducible after reset
        if isinstance(result1, dict):
            for key in result1:
                assert result1[key] == result3[key], f"Reset failed for {key}"
        else:
            assert result1 == result3


class TestMassMetricsEdgeCases:
    """Test edge cases for mass metrics."""

    def test_single_sequence_mass_er(self, test_peptide_base, batch_converter) -> None:
        """Test MassER with single identical sequence."""
        # Create single sequence
        peptide = test_peptide_base
        _, truth = batch_converter({"sequence": [peptide], "mods": [""], "mod_sites": [""]})
        _, pred = batch_converter({"sequence": [peptide], "mods": [""], "mod_sites": [""]})

        metric = MassER(alphabet=alphabet)
        metric.update(truth, pred)
        result = metric.compute()

        # Identical sequences should have 0 error rate
        assert result == 0.0
        logger.info(f"Single identical sequence ER: {result}")

    def test_completely_different_mass_er(self, test_peptide_base, test_peptide_different, batch_converter) -> None:
        """Test MassER with completely different sequences."""
        _, truth = batch_converter({"sequence": [test_peptide_base], "mods": [""], "mod_sites": [""]})
        _, pred = batch_converter({"sequence": [test_peptide_different], "mods": [""], "mod_sites": [""]})

        metric = MassER(alphabet=alphabet)
        metric.update(truth, pred)
        result = metric.compute()

        # Completely different sequences should have high error rate
        assert result > 0.5
        logger.info(f"Completely different sequences ER: {result}")


@pytest.mark.parametrize("cost", [0, 1, 3])
def test_peptide_edit_distance_keeps_exact_matches_in_mean(cost: int) -> None:
    metric = PeptideLevenshtein(alphabet=alphabet, substitution_cost=cost)
    pred = torch.tensor([[4, 5, 5], [5, 6, 4]])
    target = torch.tensor([[4, 5, 5], [6, 4, alphabet.padding_idx]])
    metric.update(pred[:1], target[:1])
    metric.update(pred[1:], target[1:])
    strings = [alphabet.decode(rows, to_single_char=True, remove_special_tokens=True) for rows in (pred, target)]
    assert metric.compute() == edit_distance(*strings, substitution_cost=cost)


def test_peptide_jaccard_symmetric(test_peptide_base, batch_converter):
    """Test that Jaccard similarity is symmetric."""
    pep1 = test_peptide_base
    pep2 = "EDITPEP"

    _, truth1 = batch_converter({"sequence": [pep1], "mods": [""], "mod_sites": [""]})
    _, pred1 = batch_converter({"sequence": [pep2], "mods": [""], "mod_sites": [""]})

    _, truth2 = batch_converter({"sequence": [pep2], "mods": [""], "mod_sites": [""]})
    _, pred2 = batch_converter({"sequence": [pep1], "mods": [""], "mod_sites": [""]})

    metric1 = PeptideJaccard(alphabet=alphabet)
    metric1.update(truth1, pred1)
    score1 = metric1.compute()

    metric2 = PeptideJaccard(alphabet=alphabet)
    metric2.update(truth2, pred2)
    score2 = metric2.compute()

    assert score1 == score2  # Jaccard should be symmetric
    logger.info(f"Jaccard symmetry test passed: {score1} == {score2}")


@pytest.mark.parametrize("prec_charge", [torch.tensor([0]), torch.tensor([-2])])
def test_mass_matches_precursor_rejects_non_positive_charge(test_peptide_base, batch_converter, prec_charge):
    _, pep = batch_converter({"sequence": [test_peptide_base], "mods": [""], "mod_sites": [""]})
    metric = MassMatchesPrecursor(alphabet=alphabet)
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        metric.update(pep, pep, prec_mz=torch.tensor([500.0]), prec_charge=prec_charge)


@pytest.mark.parametrize("prec_mz", [torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.tensor([0.0])])
def test_mass_matches_precursor_rejects_bad_mz(test_peptide_base, batch_converter, prec_mz):
    _, pep = batch_converter({"sequence": [test_peptide_base], "mods": [""], "mod_sites": [""]})
    metric = MassMatchesPrecursor(alphabet=alphabet)
    with pytest.raises(ValueError, match="Precursor mz must be finite and positive"):
        metric.update(pep, pep, prec_mz=prec_mz, prec_charge=torch.tensor([2]))


def test_mass_matches_precursor_rejects_missing_inputs(test_peptide_base, batch_converter):
    _, pep = batch_converter({"sequence": [test_peptide_base], "mods": [""], "mod_sites": [""]})
    metric = MassMatchesPrecursor(alphabet=alphabet)
    with pytest.raises(ValueError, match="Precursor charge is required"):
        metric.update(pep, pep, prec_mz=torch.tensor([500.0]), prec_charge=None)


@pytest.mark.parametrize("metric_class", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_mass_precision_recall_uses_correct_denominators(encode_peptides, metric_class):
    """Missing a target residue lowers recall while every predicted residue matches."""
    truth = encode_peptides(["ACD"])
    pred = encode_peptides(["AC"])

    result = compute_mass_metrics(truth, pred, metric_class)

    assert float(result["aa_prec"]) == 1.0
    assert float(result["aa_recall"]) == pytest.approx(2 / 3)
    assert float(result["pep_recall"]) == 0.0
    assert float(result["pep_precision"]) == 0.0


def test_dataset_mass_alignment_preserves_full_and_truncated_peptides(hydra_config):
    controller = InferenceMixin()
    # The table carries no isolation windows.
    controller.config = hydra_config(config_name="inference", overrides=["inference.precursor_match_mode=ppm"])
    controller.alphabet = alphabet
    prefix = alphabet.encode("A" * 100, "", "")
    target = [*prefix, *alphabet.encode("G", "", "")]
    prediction = [*prefix, *alphabet.encode("W", "", "")]
    table = pd.DataFrame(
        {
            "peptide_prediction": [prediction, target, target],
            "truth": [target] * 3,
            "score": [0.9, 0.8, 0.7],
            "prec_mz": [600.0] * 3,
            "prec_charge": [2] * 3,
        }
    )
    metrics = controller.compute_dataset_metrics(table)
    assert metrics["test/mass_precision_recall_batched"]["pep_recall"].item() == torch.tensor(2 / 3).item()
    assert metrics["test/mass_precision_recall"]["pep_recall"] == 1.0
    assert metrics["test/mass_recall_at_fdr"]["recall"] == 1.0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestMultiGPUConsistency:
    """Test that metrics return the same values when run on multiple GPUs.

    These tests verify that distributed training works correctly by:
    1. Running metrics on a single device
    2. Splitting the batch across multiple devices and running metrics
    3. Manually aggregating results from each device (simulating what
       ``dist_reduce_fx`` does in PyTorch Lightning's distributed training)
    4. Comparing the aggregated multi-GPU results with the single-GPU results
       to ensure they match

    The manual aggregation step is crucial because it tests that the metric's
    ``dist_reduce_fx`` parameter (set to "sum" or "cat" depending on the metric)
    correctly aggregates state variables across devices. Each test manually
    performs the same aggregation that would happen automatically during
    distributed training.

    Notes
    -----
    These tests require at least 2 GPUs to run.
    """

    def test_peptide_recovery_multigpu(self, request) -> None:
        """Test PeptideRecovery returns same values on single GPU vs multiple GPUs."""
        truth, pred, _peptide_pairs = prepare_peptides(request.getfixturevalue("exact_match_peptides"))

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = PeptideRecovery(alphabet=alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [PeptideRecovery(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        total_matches = sum(m.matches.cpu() for m in metrics_multi)
        total_count = sum(m.count.cpu() for m in metrics_multi)
        result_multi = total_matches.float() / total_count.float()

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideRecovery multi-GPU test passed: {result_single} == {result_multi}")

    def test_peptide_levenshtein_multigpu(self, request) -> None:
        """Test PeptideLevenshtein returns same values on single GPU vs multiple GPUs."""
        truth, pred, _peptide_pairs = prepare_peptides(request.getfixturevalue("similar_peptides"))

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = PeptideLevenshtein(alphabet=alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [PeptideLevenshtein(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        total_distance = 0.0
        total_count = 0
        for metric, split_idx in zip(metrics_multi, splits, strict=False):
            # Each metric computes average distance for its split
            metric_result = metric.compute().cpu()
            batch_count = len(split_idx)
            total_distance += metric_result.item() * batch_count
            total_count += batch_count

        result_multi = torch.tensor(total_distance / total_count if total_count > 0 else 0.0)

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideLevenshtein multi-GPU test passed: {result_single} == {result_multi}")

    def test_peptide_jaccard_multigpu(self, request) -> None:
        """Test PeptideJaccard returns same values on single GPU vs multiple GPUs."""
        truth, pred, _peptide_pairs = prepare_peptides(request.getfixturevalue("different_order_peptides"))

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = PeptideJaccard(alphabet=alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [PeptideJaccard(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        total_jaccard = sum(m.jaccard.cpu() for m in metrics_multi)
        total_count = sum(m.total.cpu() for m in metrics_multi)
        result_multi = total_jaccard / total_count

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideJaccard multi-GPU test passed: {result_single} == {result_multi}")

    def test_peptide_jaccard_count_multigpu(self, request) -> None:
        """Test PeptideJaccardCount returns same values on single GPU vs multiple GPUs."""
        truth, pred, _peptide_pairs = prepare_peptides(request.getfixturevalue("different_counts_peptides"))

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = PeptideJaccardCount(alphabet=alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [PeptideJaccardCount(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        total_matches = sum(m.value_count_matches.cpu() for m in metrics_multi)
        total_counts = sum(m.total_target_counts.cpu() for m in metrics_multi)
        result_multi = total_matches / total_counts

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideJaccardCount multi-GPU test passed: {result_single} == {result_multi}")

    @pytest.mark.parametrize(
        ("peptides_fixture", "expected"),
        [
            ("exact_match_peptides", 1.0),
            ("different_order_peptides", 0.1667),
            ("substring_peptides", 0.7679),
            ("similar_peptides", 0.6190),
            ("different_counts_peptides", 0.6161),
            ("completely_different_peptides", 0.0),
            ("exact_match_peptides_single_sequence", 1.0),
            ("similar_peptides_single_sequence", 0.8571),
            ("completely_different_peptides_single_sequence", 0.0),
        ],
    )
    def test_amino_acid_metric_multigpu(self, request, peptides_fixture, expected) -> None:
        """Test AminoAcidMetric returns same values on single GPU vs multiple GPUs."""
        truth, pred, _peptide_pairs = prepare_peptides(request.getfixturevalue(peptides_fixture))

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = AminoAcidMetric(alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [AminoAcidMetric(alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            if len(split_idx) == 0:
                # Skip empty splits (can happen when batch_size < n_gpus)
                continue
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        # Aggregate metric_sum and metric_count from all GPUs (only non-zero counts)
        total_sum = sum(m.metric_sum.cpu() for m in metrics_multi if m.metric_count > 0)
        total_count = sum(m.metric_count.cpu() for m in metrics_multi if m.metric_count > 0)
        result_multi = total_sum / total_count.float() if total_count > 0 else torch.tensor(0.0)

        # Check single GPU matches expected value
        assert result_single.cpu().item() == pytest.approx(expected, abs=1e-4), (
            f"Single GPU result {result_single} differs from expected {expected}"
        )

        # Check multi-GPU matches expected value
        assert result_multi.item() == pytest.approx(expected, abs=1e-4), (
            f"Multi-GPU result {result_multi} differs from expected {expected}"
        )

        # Check single-GPU and multi-GPU are equivalent
        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(
            f"AminoAcidMetric[{peptides_fixture}] multi-GPU test passed: "
            f"single={result_single.item():.4f}, multi={result_multi.item():.4f}, expected={expected}"
        )

    def test_mass_er_multigpu(self, request) -> None:
        """Test MassER returns same values on single GPU vs multiple GPUs."""
        truth, pred, _confidences, _, _, _data = prepare_mass_peptides("peptides_with_confidence", request)

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = MassER(alphabet=alphabet).to(device)
        metric_single.update(truth.to(device), pred.to(device))
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [MassER(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        total_er = sum(m.aa_er.cpu() for m in metrics_multi)
        total_count = sum(m.count.cpu() for m in metrics_multi)
        result_multi = total_er.float() / total_count.float()

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"MassER multi-GPU test passed: {result_single} == {result_multi}")

    def test_mass_matches_precursor_multigpu(self, request) -> None:
        """Test MassMatchesPrecursor returns same values on single GPU vs multiple GPUs."""
        truth, pred, _, precursor_mzs, precursor_charges, _data = prepare_mass_peptides(
            "peptides_with_precursor_info", request
        )

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = MassMatchesPrecursor(alphabet=alphabet).to(device)
        metric_single.update(
            truth.to(device),
            pred.to(device),
            prec_mz=precursor_mzs.to(device),
            prec_charge=precursor_charges.to(device),
        )
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [MassMatchesPrecursor(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            prec_mz_split = precursor_mzs[split_idx].to(device)
            prec_charge_split = precursor_charges[split_idx].to(device)
            metric.update(truth_split, pred_split, prec_mz=prec_mz_split, prec_charge=prec_charge_split)

        total_count = sum(m.count.cpu() for m in metrics_multi)
        result_multi = {
            "matches_truth": sum(m.matches_truth.cpu() for m in metrics_multi).float() / total_count.float(),
            "matches_preds": sum(m.matches_preds.cpu() for m in metrics_multi).float() / total_count.float(),
            "delta_mass_ppm_truth_isotope_0": sum(m.delta_mass_ppm_truth_isotope_0.cpu() for m in metrics_multi).float()
            / total_count.float(),
            "delta_mass_ppm_truth_isotope_1": sum(m.delta_mass_ppm_truth_isotope_1.cpu() for m in metrics_multi).float()
            / total_count.float(),
            "delta_mass_ppm_preds_isotope_0": sum(m.delta_mass_ppm_preds_isotope_0.cpu() for m in metrics_multi).float()
            / total_count.float(),
            "delta_mass_ppm_preds_isotope_1": sum(m.delta_mass_ppm_preds_isotope_1.cpu() for m in metrics_multi).float()
            / total_count.float(),
        }

        # Compare all keys
        for key in result_single:
            assert torch.allclose(result_single[key].cpu(), result_multi[key], rtol=1e-5), (
                f"Multi-GPU result for {key} {result_multi[key]} differs from single GPU {result_single[key]}"
            )

        logger.info("MassMatchesPrecursor multi-GPU test passed")

    def test_mass_precision_recall_batched_multigpu(self, request) -> None:
        """Test MassPrecisionRecallBatched returns same values on single GPU vs multiple GPUs."""
        truth, pred, confidences, _, _, _data = prepare_mass_peptides("peptides_with_confidence", request)

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = MassPrecisionRecallBatched(alphabet=alphabet).to(device)
        prec_mz = torch.zeros(len(truth), device=device)
        prec_charge = torch.ones(len(truth), dtype=torch.int, device=device)
        metric_single.update(
            truth.to(device),
            pred.to(device),
            prec_mz=prec_mz,
            prec_charge=prec_charge,
            conf=confidences.to(device),
        )
        result_single = metric_single.compute()

        # Multi-GPU test - split batch across 2 GPUs
        n_gpus = min(2, torch.cuda.device_count())
        batch_size = truth.shape[0]
        # Calculate split sizes to distribute all sequences across GPUs
        base_size = batch_size // n_gpus
        remainder = batch_size % n_gpus
        split_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_gpus)]
        splits = torch.split(torch.arange(batch_size), split_sizes)

        metrics_multi = [MassPrecisionRecallBatched(alphabet=alphabet).to(f"cuda:{i}") for i in range(n_gpus)]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            conf_split = confidences[split_idx].to(device)
            prec_mz_split = torch.zeros(len(split_idx), device=device)
            prec_charge_split = torch.ones(len(split_idx), dtype=torch.int, device=device)
            metric.update(
                truth_split,
                pred_split,
                prec_mz=prec_mz_split,
                prec_charge=prec_charge_split,
                conf=conf_split,
            )

        n_targ_pep = sum(m.n_targ_pep.cpu() for m in metrics_multi)
        n_targ_aa = sum(m.n_targ_aa.cpu() for m in metrics_multi)
        n_pred_aa = sum(m.n_pred_aa.cpu() for m in metrics_multi)
        n_match_aa = sum(m.n_match_aa.cpu() for m in metrics_multi)
        n_pred_pep = sum(m.n_pred_pep.cpu() for m in metrics_multi)
        n_match_pep = sum(m.n_match_pep.cpu() for m in metrics_multi)

        pep_recall = n_match_pep.float() / n_targ_pep.float()
        aa_recall = n_match_aa.float() / n_targ_aa.float()

        if n_pred_pep == 0:
            pep_precision = torch.tensor(1.0)
            aa_prec = torch.tensor(1.0)
        else:
            pep_precision = n_match_pep.float() / n_pred_pep.float()
            aa_prec = n_match_aa.float() / n_pred_aa.float()

        result_multi = {
            "aa_prec": aa_prec,
            "aa_recall": aa_recall,
            "pep_recall": pep_recall,
            "pep_precision": pep_precision,
        }

        # Compare all keys
        for key in result_single:
            assert torch.allclose(result_single[key].cpu(), result_multi[key], rtol=1e-5), (
                f"Multi-GPU result for {key} {result_multi[key]} differs from single GPU {result_single[key]}"
            )

        logger.info("MassPrecisionRecallBatched multi-GPU test passed")


@pytest.mark.parametrize("metric_type", [MassAUC, MassRecallAtFDR, MassPrecisionRecall])
@pytest.mark.parametrize("input_shape", ["1d", "2d", "batches"])
@pytest.mark.parametrize("max_len", [3, 7])
def test_unbatched_token_metrics_normalize_without_truncating(metric_type, input_shape, max_len):
    predictions = [torch.tensor(alphabet.encode(sequence, "", "")) for sequence in ["PEPTIDE", "PEPMIDE", "PEPTLDE"]]
    references = [torch.tensor(alphabet.encode("PEPTIDE", "", "")) for _ in predictions]
    confidence = torch.tensor([0.9, 0.8, 0.7])
    if input_shape == "1d":
        preds, targets, confidence = predictions[1], references[1], confidence[1:2]
        expected_preds, expected_targets = predictions[1:2], references[1:2]
    elif input_shape == "2d":
        preds, targets = torch.stack(predictions), torch.stack(references)
        expected_preds, expected_targets = predictions, references
    else:
        preds = [torch.stack(predictions[:2]), predictions[2].unsqueeze(0)]
        targets = [torch.stack(references[:2]), references[2].unsqueeze(0)]
        expected_preds, expected_targets = predictions, references
    metric = metric_type(alphabet, max_len=max_len)
    pred_masses = alphabet.get_residue_masses(expected_preds)
    target_masses = alphabet.get_residue_masses(expected_targets)
    expected = metric.compute_masses(pred_masses, target_masses, confidence)
    result = metric.compute_unbatched(preds, targets, None, None, confidence)
    assert result == pytest.approx(expected)
    if metric_type is MassAUC and input_shape != "1d":
        assert result > 0
    elif metric_type is MassPrecisionRecall:
        expected_recall = 0.0 if input_shape == "1d" else 2 / 3
        assert result["pep_recall"] == pytest.approx(expected_recall)


@pytest.mark.parametrize("metric_type", [MassPrecisionRecall, MassPrecisionRecallBatched])
def test_mass_precision_recall_ignores_post_eos_residues(alphabet, terminated_mass_inputs, metric_type):
    predictions, targets = terminated_mass_inputs
    metric = metric_type(alphabet)
    if metric.is_batchable:
        metric.update(predictions, targets)
        result = metric.compute()
    else:
        result = metric.compute_unbatched(predictions, targets)

    assert {name: float(value) for name, value in result.items()} == {
        "aa_prec": 1.0,
        "aa_recall": 0.5,
        "pep_precision": 1.0,
        "pep_recall": 0.5,
    }
