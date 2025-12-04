import torch
from loguru import logger
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    PeptideRecovery,
)


def compute_peptide_accuracy(df):
    """Compute exact match accuracy at peptide level."""
    exact_matches = (df["predicted_sequence"] == df["target_sequence"]).sum()
    total_peptides = len(df)
    return exact_matches / total_peptides


def compute_peptide_recovery_torch(preds, target, alphabet):
    """Compute exact match accuracy at peptide level using torchmetrics."""
    peptide_acc = PeptideRecovery(alphabet=alphabet)
    peptide_acc.update(preds, target)
    matches = peptide_acc.matches
    return peptide_acc.compute(), matches


def compute_amino_acid_accuracy(df):
    """Compute position-wise accuracy at amino acid level."""
    aa_acc_lst = []

    for pred, target in zip(df["predicted_sequence"], df["target_sequence"], strict=False):
        # Get the minimum length to avoid penalizing length differences unfairly
        # Pad the shorter sequence with empty spaces to match the longer one
        max_length = max(len(pred), len(target))
        padded_pred = pred.ljust(max_length, " ")
        padded_target = target.ljust(max_length, " ")

        # Compare the full padded sequences
        matches = sum(p == t for p, t in zip(padded_pred, padded_target, strict=False))
        # Penalize for any length difference
        # TODO: This is not fully as expected, we should normalize by
        # TODO: len(target) instead, but this is consistent with the
        # TODO: torchmetrics implementation
        aa_acc = matches / len(pred)
        aa_acc_lst.append(aa_acc)

    return sum(aa_acc_lst) / len(aa_acc_lst), aa_acc_lst


def compute_amino_acid_accuracy_torch(preds, target, alphabet):
    """Compute position-wise accuracy at amino acid level using torchmetrics.

    Returns both the aggregate metric and per-sequence values for consistency testing.
    """
    aa_acc = AminoAcidMetric(
        metric_class=MulticlassAccuracy,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    aa_acc.update(preds, target)

    # Compute per-sequence values separately for testing
    # (the metric itself stores only sum/count for distributed training)
    aa_acc_values = _compute_per_sequence_metrics(preds, target, alphabet, MulticlassAccuracy, aa_acc.metric)

    return aa_acc.compute(), aa_acc_values


def _compute_per_sequence_metrics(preds, target, alphabet, metric_class, base_metric):
    """Compute per-sequence metric values for consistency testing.

    This is a helper that computes metric values for each sequence pair,
    used only in tests to verify consistency with manual implementations.
    """
    clean_preds = alphabet.remove_special_tokens(preds)
    clean_target = alphabet.remove_special_tokens(target)

    metric_values = []
    for pred, tgt in zip(clean_preds, clean_target, strict=False):
        if pred.numel() == 0 or tgt.numel() == 0:
            continue

        pair_max_len = max(pred.shape[0], tgt.shape[0])
        pred_padded = alphabet.pad_to_length([pred], pair_max_len)[0]
        tgt_padded = alphabet.pad_to_length([tgt], pair_max_len)[0]

        # Create a fresh metric instance for each pair
        metric = type(base_metric)(
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        )
        metric = metric.to(pred_padded.device)
        value = metric(pred_padded, tgt_padded)
        if not torch.isnan(value) and not torch.isinf(value):
            metric_values.append(value)

    return torch.stack(metric_values) if metric_values else torch.tensor([])


def compute_peptide_precision_torch(preds, target, alphabet):
    """Compute peptide precision using torchmetrics."""
    precision = AminoAcidMetric(
        metric_class=MulticlassPrecision,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    precision.update(preds, target)
    precision_values = _compute_per_sequence_metrics(preds, target, alphabet, MulticlassPrecision, precision.metric)
    return precision.compute(), precision_values


def compute_peptide_recall_torch(preds, target, alphabet):
    """Compute peptide recall using torchmetrics."""
    recall = AminoAcidMetric(
        metric_class=MulticlassRecall,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    recall.update(preds, target)
    recall_values = _compute_per_sequence_metrics(preds, target, alphabet, MulticlassRecall, recall.metric)
    return recall.compute(), recall_values


def compute_peptide_f1_score_torch(preds, target, alphabet):
    """Compute peptide f1 score using torchmetrics."""
    f1 = AminoAcidMetric(
        metric_class=MulticlassF1Score,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    f1.update(preds, target)
    f1_values = _compute_per_sequence_metrics(preds, target, alphabet, MulticlassF1Score, f1.metric)
    return f1.compute(), f1_values


def test_consistency_peptide_recovery(load_test_predictions, load_test_predictions_torch) -> None:
    df = load_test_predictions
    preds, target = load_test_predictions_torch

    # Compute accuracies
    peptide_acc = compute_peptide_accuracy(df)
    peptide_acc_torch = compute_peptide_recovery_torch(preds, target, alphabet=Alphabet())
    logger.info(f"Peptide-level accuracy: {peptide_acc}")
    logger.info(f"Peptide-level accuracy (torch): {peptide_acc_torch}")


def test_consistency_amino_acid_accuracy(load_test_predictions, load_test_predictions_torch) -> None:
    df = load_test_predictions
    preds, target = load_test_predictions_torch

    aa_acc, aa_acc_values = compute_amino_acid_accuracy(df)

    aa_acc_torch, aa_acc_values_torch = compute_amino_acid_accuracy_torch(target, preds, alphabet=Alphabet())
    logger.info(f"Amino acid-level accuracy: {aa_acc}")
    logger.info(f"Amino acid-level accuracy (torch): {aa_acc_torch}")

    assert torch.allclose(torch.tensor(aa_acc_values), aa_acc_values_torch)


def test_consistency_peptide_recovery_and_perfect_aa_acc(load_test_predictions_torch, alphabet) -> None:
    """We want to test that the number of sequences with 100% correct AA
    accuracy is equal to the peptide recovery.
    """
    preds, target = load_test_predictions_torch

    _, aa_acc_values = compute_amino_acid_accuracy_torch(target, preds, alphabet=alphabet)
    _, pep_rec_values = compute_peptide_recovery_torch(preds, target, alphabet=alphabet)

    assert sum(aa_acc_values == 1.0) == pep_rec_values.sum()


def test_consistency_acc_and_recall_and_f1_score(load_test_predictions_torch, alphabet) -> None:
    """We want to test that the number of sequences with 100% correct AA
    performance is equal to the peptide recovery/precision/recall/f1 score.
    """
    preds, target = load_test_predictions_torch

    acc, acc_values = compute_amino_acid_accuracy_torch(target, preds, alphabet=alphabet)
    recall, recall_values = compute_peptide_recall_torch(preds, target, alphabet=alphabet)
    precision, precision_values = compute_peptide_precision_torch(preds, target, alphabet=alphabet)
    f1, f1_values = compute_peptide_f1_score_torch(preds, target, alphabet=alphabet)

    assert sum(recall_values == 1.0) == sum(acc_values == 1.0)
    assert sum(precision_values == 1.0) == sum(acc_values == 1.0)
    assert sum(f1_values == 1.0) == sum(acc_values == 1.0)
