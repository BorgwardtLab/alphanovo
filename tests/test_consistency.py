import pandas as pd
import pytest
import torch
from loguru import logger
from pyprojroot import here
from torchmetrics.classification import MulticlassAccuracy

from alphapeptseq.model.metrics import (
    AminoAcidMetric,
    PeptideRecovery,
)
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens


@pytest.fixture
def load_test_predictions():
    predictions_path = here() / "tests/test_data/peptide_predictions.csv"
    df = pd.read_csv(predictions_path)
    return df


@pytest.fixture
def load_test_predictions_torch():
    preds = torch.load(
        here() / "tests/test_data/raw_predictions.pt", weights_only=True
    )
    target = torch.load(
        here() / "tests/test_data/raw_targets.pt", weights_only=True
    )
    return preds, target


def compute_peptide_accuracy(df):
    """Compute exact match accuracy at peptide level"""
    exact_matches = (df["predicted_sequence"] == df["target_sequence"]).sum()
    total_peptides = len(df)
    return exact_matches / total_peptides


def compute_peptide_accuracy_torch(preds, target, alphabet):
    """Compute exact match accuracy at peptide level using torchmetrics"""
    peptide_acc = PeptideRecovery(alphabet=alphabet)
    peptide_acc.update(preds, target)
    return peptide_acc.compute()


def compute_amino_acid_accuracy(df):
    """Compute position-wise accuracy at amino acid level"""
    aa_acc_lst = []

    for pred, target in zip(df["predicted_sequence"], df["target_sequence"]):
        # Get the minimum length to avoid penalizing length differences unfairly
        # Pad the shorter sequence with empty spaces to match the longer one
        max_length = max(len(pred), len(target))
        padded_pred = pred.ljust(max_length, " ")
        padded_target = target.ljust(max_length, " ")

        # Compare the full padded sequences
        matches = sum(p == t for p, t in zip(padded_pred, padded_target))
        # Penalize for any length difference
        aa_acc = matches / len(pred)
        aa_acc_lst.append(aa_acc)

    return sum(aa_acc_lst) / len(aa_acc_lst), aa_acc_lst


def compute_amino_acid_accuracy_torch(preds, target, alphabet):
    """Compute position-wise accuracy at amino acid level using torchmetrics"""
    aa_acc = AminoAcidMetric(
        metric_class=MulticlassAccuracy,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    aa_acc.update(preds, target)
    aa_acc_values = aa_acc.sequence_metrics
    return aa_acc.compute(), aa_acc_values


def test_consistency_peptide_recovery(
    load_test_predictions, load_test_predictions_torch
):
    df = load_test_predictions
    preds, target = load_test_predictions_torch

    # Compute accuracies
    peptide_acc = compute_peptide_accuracy(df)
    peptide_acc_torch = compute_peptide_accuracy_torch(
        preds, target, alphabet=Alphabet(tokens)
    )
    logger.info(f"Peptide-level accuracy: {peptide_acc}")
    logger.info(f"Peptide-level accuracy (torch): {peptide_acc_torch}")


def test_consistency_amino_acid_accuracy(
    load_test_predictions, load_test_predictions_torch
):
    df = load_test_predictions
    preds, target = load_test_predictions_torch

    aa_acc, aa_acc_values = compute_amino_acid_accuracy(df)

    aa_acc_torch, aa_acc_values_torch = compute_amino_acid_accuracy_torch(
        target, preds, alphabet=Alphabet(tokens)
    )
    logger.info(f"Amino acid-level accuracy: {aa_acc}")
    logger.info(f"Amino acid-level accuracy (torch): {aa_acc_torch}")

    assert torch.allclose(torch.tensor(aa_acc_values), aa_acc_values_torch)
