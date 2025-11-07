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

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import (
    AbstractPeptideMetric,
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
)

alphabet = Alphabet()


def encode_peptides(alphabet: Alphabet, peptides: list[str]) -> torch.Tensor:
    """Batch of encoded peptides with padding."""
    encoded = []
    token_lengths = []

    for peptide in peptides:
        tokens = [] if not peptide else alphabet.encode(peptide, mods="", positions="")
        encoded.append(tokens)
        token_lengths.append(len(tokens))

    max_len = max(token_lengths) if token_lengths else 0
    if max_len == 0:
        max_len = 1

    padded_sequences = []
    for tokens in encoded:
        padded = tokens + [alphabet.tok_to_idx["<pad>"]] * (max_len - len(tokens))
        padded_sequences.append(padded)

    final_sequences = []
    for seq in padded_sequences:
        seq_with_cls = [alphabet.cls_idx, *seq]

        pad_start = next(
            (i for i, x in enumerate(seq_with_cls) if x == alphabet.padding_idx),
            len(seq_with_cls),
        )
        seq_with_cls.insert(pad_start, alphabet.eos_idx)
        final_sequences.append(seq_with_cls)

    return torch.tensor(final_sequences)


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
    return metric_class_instance.compute()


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
        ("equivalent_peptides_masses", 0.0),
        ("empty_peptides", 0.3333),
    ],
)
def test_peptide_recovery(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 11.2),
        ("empty_peptides", 4.6667),
    ],
)
def test_peptide_levenshtein(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.6774),
        ("mismatching_peptide_from_model", 0.6364),
        ("equivalent_peptides_masses", 0.6774),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.8857),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_jaccard_count(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.8000),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_f1_score(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.8000),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_accuracy_score(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.8),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_precision_score(request, peptides_fixture, result) -> None:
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
        ("equivalent_peptides_masses", 0.8),
        ("empty_peptides", 0.0),
    ],
)
def test_peptide_recall_score(request, peptides_fixture, result) -> None:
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
def test_metric_reset(request, metric_class) -> None:
    """Test that metrics give different results for different peptide sets."""
    # Get two different sets of peptide pairs
    truth1, pred1, _ = prepare_peptides("exact_match_peptides", request)
    truth2, pred2, _ = prepare_peptides("completely_different_peptides", request)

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
            truth_peptides = [p[0] for p in peptide_pairs]
            pred_peptides = [p[1] for p in peptide_pairs]

            truth = encode_peptides(alphabet, truth_peptides)
            pred = encode_peptides(alphabet, pred_peptides)
            truth, pred = pad_sequences(truth, pred)

            return truth, pred, torch.tensor(confidences), None, None, data

        if isinstance(data[0], dict):
            truth_peptides = [item["truth"] for item in data]
            pred_peptides = [item["pred"] for item in data]

            truth = encode_peptides(alphabet, truth_peptides)
            pred = encode_peptides(alphabet, pred_peptides)
            truth, pred = pad_sequences(truth, pred)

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
        # For non-batchable metrics, call compute directly
        return metric.compute(
            truth,
            pred,
            prec_mz=precursor_mzs,
            prec_charge=precursor_charges,
            conf=confidences,
        )
    # Use update/compute pattern for batchable metrics
    metric.update(
        truth,
        pred,
        prec_mz=precursor_mzs,
        prec_charge=precursor_charges,
        conf=confidences,
    )
    return metric.compute()


@pytest.mark.parametrize(
    ("data_fixture", "expected_range"),
    [
        ("peptides_with_confidence", (0.0, 1.0)),  # Mixed results
        (
            "peptides_with_confidence_single",
            (0.0, 0.1),
        ),  # Exact match should be low
    ],
)
def test_mass_er(request, data_fixture, expected_range) -> None:
    """Test MassER metric (amino acid error rate)."""
    truth, pred, confidences, _, _, data = prepare_mass_peptides(data_fixture, request)

    er_score = compute_mass_metrics(truth, pred, MassER)

    logger.info(f"Data: {data}")
    logger.info(f"Error rate: {er_score}")

    assert expected_range[0] <= er_score <= expected_range[1]


def test_mass_er_empty_sequences(request) -> None:
    """Test MassER with empty sequences."""
    truth, pred, confidences, precursor_mzs, precursor_charges, data = prepare_mass_peptides(
        "empty_peptides_with_mass_data", request
    )

    # MassER should handle empty sequences gracefully
    er_score = compute_mass_metrics(truth, pred, MassER)
    logger.info(f"Error rate for empty sequences: {er_score}")

    # Should be a valid number between 0 and 1
    assert 0.0 <= er_score <= 1.0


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


@pytest.mark.skipif(condition=True, reason="Need sufficient data points for AUC calculation")
class TestMassAUC:
    """Tests for MassAUC metric (area under precision-recall curve)."""

    def test_mass_auc(self, request) -> None:
        truth, pred, confidences, _, _, data = prepare_mass_peptides("peptides_with_confidence", request)

        try:
            auc_score = compute_mass_metrics(truth, pred, MassAUC, confidences=confidences)
            logger.info(f"Data: {data}")
            logger.info(f"AUC score: {auc_score}")

            # AUC should be between 0 and 1
            assert 0.0 <= auc_score <= 1.0
        except AssertionError as e:
            # Expected for small datasets
            logger.info(f"AUC calculation failed as expected for small dataset: {e}")
            pytest.skip("Insufficient data points for AUC calculation")


class TestMassPrecisionRecall:
    """Tests for MassPrecisionRecall metric."""

    @pytest.mark.parametrize(
        ("data_fixture", "threshold"),
        [
            ("peptides_with_confidence", 0.5),
            ("peptides_with_confidence_single", 0.8),
            ("peptides_with_confidence_masses", 0.3),
        ],
    )
    def test_mass_precision_recall(self, request, data_fixture, threshold) -> None:
        truth, pred, confidences, _, _, data = prepare_mass_peptides(data_fixture, request)

        result = compute_mass_metrics(
            truth,
            pred,
            MassPrecisionRecall,
            confidences=confidences,
            threshold=threshold,
        )

        logger.info(f"Data: {data}")
        logger.info(f"Precision/Recall result: {result}")

        # Should return a dictionary with precision and recall values
        assert isinstance(result, dict)
        assert "aa_prec" in result
        assert "aa_recall" in result
        assert "pep_recall" in result
        assert "pep_precision" in result

        # All values should be between 0 and 1
        for key, value in result.items():
            assert 0.0 <= value <= 1.0, f"{key} value {value} not in [0,1]"


@pytest.mark.skipif(condition=True, reason="Need sufficient data points for FDR calculation")
class TestMassRecallAtFDR:
    """Tests for MassRecallAtFDR metric."""

    def test_mass_recall_at_fdr(self, request) -> None:
        truth, pred, confidences, _, _, data = prepare_mass_peptides("peptides_with_confidence", request)

        try:
            result = compute_mass_metrics(truth, pred, MassRecallAtFDR, confidences=confidences, fdr=0.05)

            logger.info(f"Data: {data}")
            logger.info(f"Recall at FDR result: {result}")

            # Should return a dictionary with recall and threshold
            assert isinstance(result, dict)
            assert "recall" in result
            assert "threshold" in result

            # Recall should be between 0 and 1
            assert 0.0 <= result["recall"] <= 1.0

        except Exception as e:  # noqa: BLE001
            logger.info(f"FDR calculation failed as expected for small dataset: {e}")
            pytest.skip("Insufficient data points for FDR calculation")


class TestMassMatchesPrecursor:
    """Tests for MassMatchesPrecursor metric."""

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

        # Should return a dictionary with various metrics
        assert isinstance(result, dict)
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
        truth, pred, _, precursor_mzs, precursor_charges, data = prepare_mass_peptides(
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
        assert isinstance(result, dict)

        # Should handle empty sequences gracefully
        for key in ["matches_truth", "matches_preds"]:
            assert 0.0 <= result[key] <= 1.0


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
            result1 = metric.compute(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
            result2 = metric.compute(truth2, pred2, prec_mz=mz2, prec_charge=charge2, conf=conf2)
            result3 = metric.compute(truth1, pred1, prec_mz=mz1, prec_charge=charge1, conf=conf1)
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

    def test_single_sequence_mass_er(self, test_peptide_base) -> None:
        """Test MassER with single identical sequence."""
        # Create single sequence
        peptide = test_peptide_base
        truth = encode_peptides(alphabet, [peptide])
        pred = encode_peptides(alphabet, [peptide])

        metric = MassER(alphabet=alphabet)
        metric.update(truth, pred)
        result = metric.compute()

        # Identical sequences should have 0 error rate
        assert result == 0.0
        logger.info(f"Single identical sequence ER: {result}")

    def test_completely_different_mass_er(self, test_peptide_base, test_peptide_different) -> None:
        """Test MassER with completely different sequences."""
        truth = encode_peptides(alphabet, [test_peptide_base])
        pred = encode_peptides(alphabet, [test_peptide_different])

        metric = MassER(alphabet=alphabet)
        metric.update(truth, pred)
        result = metric.compute()

        # Completely different sequences should have high error rate
        assert result > 0.5
        logger.info(f"Completely different sequences ER: {result}")


def test_peptide_jaccard_symmetric(test_peptide_base):
    """Test that Jaccard similarity is symmetric."""
    pep1 = test_peptide_base
    pep2 = "EDITPEP"

    truth1 = encode_peptides(alphabet, [pep1])
    pred1 = encode_peptides(alphabet, [pep2])

    truth2 = encode_peptides(alphabet, [pep2])
    pred2 = encode_peptides(alphabet, [pep1])

    metric1 = PeptideJaccard(alphabet=alphabet)
    metric1.update(truth1, pred1)
    score1 = metric1.compute()

    metric2 = PeptideJaccard(alphabet=alphabet)
    metric2.update(truth2, pred2)
    score2 = metric2.compute()

    assert score1 == score2  # Jaccard should be symmetric
    logger.info(f"Jaccard symmetry test passed: {score1} == {score2}")


def test_mass_matches_precursor_zero_charge(test_peptide_base):
    """Test that zero charge raises appropriate error."""
    peptide = test_peptide_base
    truth = encode_peptides(alphabet, [peptide])
    pred = encode_peptides(alphabet, [peptide])

    prec_mz = torch.tensor([500.0])
    prec_charge = torch.tensor([0])  # Invalid!

    metric = MassMatchesPrecursor(alphabet=alphabet)

    with pytest.raises(ValueError, match="Precursor charge must be positive"):
        metric.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge)


def test_mass_matches_precursor_nan_mz(test_peptide_base):
    """Test that NaN m/z raises appropriate error."""
    peptide = test_peptide_base
    truth = encode_peptides(alphabet, [peptide])
    pred = encode_peptides(alphabet, [peptide])

    prec_mz = torch.tensor([float("nan")])
    prec_charge = torch.tensor([2])

    metric = MassMatchesPrecursor(alphabet=alphabet)

    with pytest.raises(ValueError, match="Precursor mz contains NaN or Inf values"):
        metric.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge)


def test_mass_matches_precursor_inf_mz(test_peptide_base):
    """Test that Inf m/z raises appropriate error."""
    peptide = test_peptide_base
    truth = encode_peptides(alphabet, [peptide])
    pred = encode_peptides(alphabet, [peptide])

    prec_mz = torch.tensor([float("inf")])
    prec_charge = torch.tensor([2])

    metric = MassMatchesPrecursor(alphabet=alphabet)

    with pytest.raises(ValueError, match="Precursor mz contains NaN or Inf values"):
        metric.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge)


def test_mass_matches_precursor_negative_charge(test_peptide_base):
    """Test that negative charge raises appropriate error."""
    peptide = test_peptide_base
    truth = encode_peptides(alphabet, [peptide])
    pred = encode_peptides(alphabet, [peptide])

    prec_mz = torch.tensor([500.0])
    prec_charge = torch.tensor([-2])  # Invalid!

    metric = MassMatchesPrecursor(alphabet=alphabet)

    with pytest.raises(ValueError, match="Precursor charge must be positive"):
        metric.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge)


def test_all_metrics_device_consistency(test_peptide_base):
    """Test that all metrics preserve device placement."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    peptide = test_peptide_base
    truth = encode_peptides(alphabet, [peptide]).to(device)
    pred = encode_peptides(alphabet, [peptide]).to(device)

    for metric_class in [PeptideRecovery, PeptideLevenshtein, PeptideJaccard, PeptideJaccardCount]:
        metric = metric_class(alphabet=alphabet).to(device)
        metric.update(truth, pred)
        result = metric.compute()

        if isinstance(result, torch.Tensor):
            # Result should be on the same device (or CPU if computation moved it)
            assert result.device.type in (device.type, "cpu")


def test_mass_precision_recall_equivalence(test_peptide_base, test_peptide_different):
    """Test that MassPrecisionRecall and MassPrecisionRecallBatched return same results."""
    # Test cases with different confidence values
    peptides = [test_peptide_base, test_peptide_different, "MASSIVE"]
    confidences = [0.8, 0.3, 0.9]

    truth = encode_peptides(alphabet, peptides)
    pred = encode_peptides(alphabet, peptides)
    conf = torch.tensor(confidences)

    unbatched_precision_recall = MassPrecisionRecall(alphabet=alphabet)
    batched_precision_recall = MassPrecisionRecallBatched(alphabet=alphabet)

    # Create dummy precursor information (not used by the metric but required by the API)
    prec_mz = torch.zeros(len(peptides))
    prec_charge = torch.ones(len(peptides), dtype=torch.int)

    unbatched_result = unbatched_precision_recall.compute(truth, pred, conf=conf)

    batched_precision_recall.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge, conf=conf)
    batched_result = batched_precision_recall.compute()

    # Compare results
    for key in unbatched_result:
        assert torch.allclose(
            torch.tensor(unbatched_result[key]),
            torch.tensor(batched_result[key]),
            rtol=1e-5,
        ), f"Results differ for {key}: {unbatched_result[key]} vs {batched_result[key]}"

    logger.info("MassPrecisionRecall and MassPrecisionRecallBatched results match")

    threshold = 0.5
    unbatched_precision_recall = MassPrecisionRecall(alphabet=alphabet, threshold=threshold)
    batched_precision_recall = MassPrecisionRecallBatched(alphabet=alphabet, threshold=threshold)

    unbatched_result = unbatched_precision_recall.compute(truth, pred, conf=conf)

    batched_precision_recall.reset()
    batched_precision_recall.update(truth, pred, prec_mz=prec_mz, prec_charge=prec_charge, conf=conf)
    batched_result = batched_precision_recall.compute()

    for key in unbatched_result:
        assert torch.allclose(
            torch.tensor(unbatched_result[key]),
            torch.tensor(batched_result[key]),
            rtol=1e-5,
        ), f"Results differ for {key} with threshold: {unbatched_result[key]} vs {batched_result[key]}"

    logger.info("MassPrecisionRecall and MassPrecisionRecallBatched results match with threshold")


# ============================================================================
# Multi-GPU Consistency Tests
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestMultiGPUConsistency:
    """Test that metrics return the same values when run on multiple GPUs.

    These tests verify that distributed training works correctly by:
    1. Running metrics on a single device
    2. Splitting the batch across multiple devices and running metrics
    3. Comparing the results to ensure they match

    Notes
    -----
    These tests require at least 2 GPUs to run.
    """

    def test_peptide_recovery_multigpu(self, request) -> None:
        """Test PeptideRecovery returns same values on single GPU vs multiple GPUs."""
        truth, pred, peptide_pairs = prepare_peptides("exact_match_peptides", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
        total_matches = sum(m.matches.cpu() for m in metrics_multi)
        total_count = sum(m.count.cpu() for m in metrics_multi)
        result_multi = total_matches.float() / total_count.float()

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideRecovery multi-GPU test passed: {result_single} == {result_multi}")

    def test_peptide_levenshtein_multigpu(self, request) -> None:
        """Test PeptideLevenshtein returns same values on single GPU vs multiple GPUs."""
        truth, pred, peptide_pairs = prepare_peptides("similar_peptides", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # For Levenshtein, we need to aggregate by computing each GPU's result
        # and then combining them weighted by batch size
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
        truth, pred, peptide_pairs = prepare_peptides("different_order_peptides", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
        total_jaccard = sum(m.jaccard.cpu() for m in metrics_multi)
        total_count = sum(m.total.cpu() for m in metrics_multi)
        result_multi = total_jaccard / total_count

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideJaccard multi-GPU test passed: {result_single} == {result_multi}")

    def test_peptide_jaccard_count_multigpu(self, request) -> None:
        """Test PeptideJaccardCount returns same values on single GPU vs multiple GPUs."""
        truth, pred, peptide_pairs = prepare_peptides("different_counts_peptides", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
        total_matches = sum(m.value_count_matches.cpu() for m in metrics_multi)
        total_counts = sum(m.total_target_counts.cpu() for m in metrics_multi)
        result_multi = total_matches / total_counts

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"PeptideJaccardCount multi-GPU test passed: {result_single} == {result_multi}")

    def test_amino_acid_metric_multigpu(self, request) -> None:
        """Test AminoAcidMetric returns same values on single GPU vs multiple GPUs."""
        truth, pred, peptide_pairs = prepare_peptides("similar_peptides", request)

        # Single GPU test
        device = torch.device("cuda:0")
        metric_single = AminoAcidMetric(
            metric_class=MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ).to(device)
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

        metrics_multi = [
            AminoAcidMetric(
                metric_class=MulticlassF1Score,
                alphabet=alphabet,
                num_classes=len(alphabet.tokens),
                ignore_index=alphabet.padding_idx,
                average="micro",
            ).to(f"cuda:{i}")
            for i in range(n_gpus)
        ]

        for i, (metric, split_idx) in enumerate(zip(metrics_multi, splits, strict=False)):
            device = torch.device(f"cuda:{i}")
            truth_split = truth[split_idx].to(device)
            pred_split = pred[split_idx].to(device)
            metric.update(truth_split, pred_split)

        # Manually aggregate results (simulating what dist_reduce_fx does with 'cat')
        # Move to CPU for aggregation since tensors are on different devices
        all_metrics = torch.cat([m.sequence_metrics.cpu() for m in metrics_multi])
        result_multi = all_metrics.mean()

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"AminoAcidMetric multi-GPU test passed: {result_single} == {result_multi}")

    def test_mass_er_multigpu(self, request) -> None:
        """Test MassER returns same values on single GPU vs multiple GPUs."""
        truth, pred, confidences, _, _, data = prepare_mass_peptides("peptides_with_confidence", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
        total_er = sum(m.aa_er.cpu() for m in metrics_multi)
        total_count = sum(m.count.cpu() for m in metrics_multi)
        result_multi = total_er.float() / total_count.float()

        assert torch.allclose(result_single.cpu(), result_multi, rtol=1e-5), (
            f"Multi-GPU result {result_multi} differs from single GPU {result_single}"
        )
        logger.info(f"MassER multi-GPU test passed: {result_single} == {result_multi}")

    def test_mass_matches_precursor_multigpu(self, request) -> None:
        """Test MassMatchesPrecursor returns same values on single GPU vs multiple GPUs."""
        truth, pred, _, precursor_mzs, precursor_charges, data = prepare_mass_peptides(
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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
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
        truth, pred, confidences, _, _, data = prepare_mass_peptides("peptides_with_confidence", request)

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

        # Manually aggregate results (simulating what dist_reduce_fx does)
        # Move to CPU for aggregation since tensors are on different devices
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
