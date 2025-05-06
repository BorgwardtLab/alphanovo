"""Methods to evaluate peptide-spectrum predictions."""

import pytest
import torch
from loguru import logger
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphapeptseq.constants import TOKENS
from alphapeptseq.tokenizers import Alphabet
from alphapeptseq.utils.metrics import (
    AbstractPeptideMetric,
    AminoAcidMetric,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
)

alphabet = Alphabet(TOKENS)


def encode_peptides(alphabet, peptides):
    """Batch of encoded peptides with padding"""

    # Encode each peptide
    encoded = []
    max_len = max(len(p) for p in peptides)

    for peptide in peptides:
        # Convert to token indices
        tokens = alphabet.encode(peptide, mods="", positions="")
        # Pad to max length
        padded = tokens + [alphabet.tok_to_idx["<pad>"]] * (
            max_len - len(tokens)
        )
        encoded.append(padded)

    for seq in encoded:
        seq.insert(0, alphabet.cls_idx)
        pad_start = next(
            (i for i, x in enumerate(seq) if x == alphabet.padding_idx),
            len(seq),
        )
        seq.insert(pad_start, alphabet.eos_idx)
    return torch.tensor(encoded)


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


def prepare_peptides(peptides_fixture, request):
    peptide_pairs = request.getfixturevalue(peptides_fixture)
    if isinstance(peptide_pairs[0][0], torch.Tensor):
        truth = torch.cat([p[0] for p in peptide_pairs])
        pred = torch.cat([p[1] for p in peptide_pairs])
    else:
        truth = encode_peptides(alphabet, [p[0] for p in peptide_pairs])
        pred = encode_peptides(alphabet, [p[1] for p in peptide_pairs])

    truth, pred = pad_sequences(truth, pred)
    return truth, pred, peptide_pairs


def compute_metrics(truth, pred, metric_class, metric_kwargs=None):
    if issubclass(metric_class, AbstractPeptideMetric):
        metric_class_instance = metric_class(**metric_kwargs)
    else:
        metric_class_instance = AminoAcidMetric(metric_class, **metric_kwargs)
    metric_class_instance.update(truth, pred)
    metric_value = metric_class_instance.compute()
    return metric_value


@pytest.mark.parametrize(
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.0),
        ("empty_peptides", 0.3333),
    ],
)
def test_peptide_recovery(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)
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
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 11.2),
        ("empty_peptides", 4.6667),
    ],
)
def test_peptide_levenshtein(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)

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
    "peptides_fixture, result",
    [
        ("exact_match_peptides", 1.0),
        ("different_order_peptides", 1.0),
        ("substring_peptides", 0.9),
        ("similar_peptides", 0.8778),
        ("different_counts_peptides", 1.0),
        ("completely_different_peptides", 0.0),
        ("corrupted_predicted_peptides", 1.0),
        ("addition_of_repeating_substrings", 0.9167),
        ("exact_match_peptides_single_sequence", 1.0),
        ("different_order_peptides_single_sequence", 1.0),
        ("substring_peptides_single_sequence", 1.0),
        ("similar_peptides_single_sequence", 0.8),
        ("different_counts_peptides_single_sequence", 1.0),
        ("completely_different_peptides_single_sequence", 0.0),
        ("corrupted_predicted_peptides_single_sequence", 1.0),
        ("mismatching_peptide_from_model", 0.7778),
        ("equivalent_peptides_masses", 0.92),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)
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
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.8857),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard_count(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)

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
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.8000),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_f1_score(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)
    f1_score = compute_metrics(
        truth,
        pred,
        MulticlassF1Score,
        metric_kwargs={
            "alphabet": alphabet,
            "num_classes": len(alphabet.tokens),
            "ignore_index": alphabet.padding_idx,
            "average": "micro",
        },
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"F1 score: {f1_score}")
    assert f1_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.8000),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_accuracy_score(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)

    accuracy_score = compute_metrics(
        truth,
        pred,
        MulticlassAccuracy,
        metric_kwargs={
            "alphabet": alphabet,
            "num_classes": len(alphabet.tokens),
            "ignore_index": alphabet.padding_idx,
            "average": "micro",
        },
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Accuracy score: {accuracy_score}")

    assert accuracy_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.8000),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_precision_score(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)

    precision_score = compute_metrics(
        truth,
        pred,
        MulticlassPrecision,
        metric_kwargs={
            "alphabet": alphabet,
            "num_classes": len(alphabet.tokens),
            "ignore_index": alphabet.padding_idx,
            "average": "micro",
        },
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Precision score: {precision_score}")
    assert precision_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    "peptides_fixture, result",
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
        ("equivalent_peptides_masses", 0.8),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_recall_score(request, peptides_fixture, result):
    # Get the actual peptide pairs from the fixture
    truth, pred, peptide_pairs = prepare_peptides(peptides_fixture, request)

    recall_score = compute_metrics(
        truth,
        pred,
        MulticlassRecall,
        metric_kwargs={
            "alphabet": alphabet,
            "num_classes": len(alphabet.tokens),
            "ignore_index": alphabet.padding_idx,
            "average": "micro",
        },
    )

    logger.info(f"Truth: {[p[0] for p in peptide_pairs]}")
    logger.info(f"Pred: {[p[1] for p in peptide_pairs]}")
    logger.info(f"Recall score: {recall_score}")
    assert recall_score == pytest.approx(result, abs=1e-4)


@pytest.mark.parametrize(
    "metric_class",
    [
        PeptideRecovery,
        PeptideLevenshtein,
        PeptideJaccard,
        PeptideJaccardCount,
        MulticlassF1Score,
        MulticlassAccuracy,
        MulticlassPrecision,
        MulticlassRecall,
    ],
)
def test_metric_reset(request, metric_class):
    """Test that metrics give different results for different peptide sets."""
    # Get two different sets of peptide pairs
    truth1, pred1, _ = prepare_peptides("exact_match_peptides", request)
    truth2, pred2, _ = prepare_peptides(
        "completely_different_peptides", request
    )

    # Create metric instance with appropriate parameters
    if issubclass(metric_class, AbstractPeptideMetric):
        metric = metric_class(alphabet=alphabet)
    else:
        metric = AminoAcidMetric(
            metric_class,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        )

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
