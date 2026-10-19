import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
)

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    PeptideRecovery,
)


def compute_peptide_recovery_torch(preds, target, alphabet):
    """Compute exact match accuracy at peptide level using torchmetrics."""
    peptide_acc = PeptideRecovery(alphabet=alphabet)
    peptide_acc.update(preds, target)
    matches = peptide_acc.matches
    return peptide_acc.compute(), matches


def compute_amino_acid_accuracy_torch(preds, target, alphabet):
    """Compute position-wise accuracy at amino acid level using torchmetrics.

    Returns both the aggregate metric and per-sequence values for consistency testing.
    """
    aa_acc = AminoAcidMetric(alphabet)
    aa_acc.update(preds, target)

    # Compute per-sequence values separately for testing
    # (the metric itself stores only sum/count for distributed training)
    aa_acc_values = _compute_per_sequence_metrics(preds, target, alphabet, MulticlassAccuracy)

    return aa_acc.compute(), aa_acc_values


def _compute_per_sequence_metrics(preds, target, alphabet, metric_class):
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
        metric = metric_class(
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        )
        metric = metric.to(pred_padded.device)
        value = metric(pred_padded, tgt_padded)
        if not torch.isnan(value) and not torch.isinf(value):
            metric_values.append(value)

    return torch.stack(metric_values) if metric_values else torch.tensor([])


def test_consistency_peptide_recovery(load_test_predictions, load_test_predictions_torch) -> None:
    """Test that DataFrame-based and torchmetrics peptide recovery agree."""
    df = load_test_predictions
    preds, target = load_test_predictions_torch

    exact_matches = (df["predicted_sequence"] == df["target_sequence"]).sum()
    peptide_acc = exact_matches / len(df)

    peptide_acc_torch, _ = compute_peptide_recovery_torch(preds, target, alphabet=Alphabet())

    assert abs(float(peptide_acc) - float(peptide_acc_torch)) < 1e-6


def test_consistency_peptide_recovery_and_perfect_aa_acc(load_test_predictions_torch, alphabet) -> None:
    """We want to test that the number of sequences with 100% correct AA
    accuracy is equal to the peptide recovery.
    """
    preds, target = load_test_predictions_torch

    _, aa_acc_values = compute_amino_acid_accuracy_torch(target, preds, alphabet=alphabet)
    _, pep_rec_values = compute_peptide_recovery_torch(preds, target, alphabet=alphabet)

    assert sum(aa_acc_values == 1.0) == pep_rec_values.sum()
