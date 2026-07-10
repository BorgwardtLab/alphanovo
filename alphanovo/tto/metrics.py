"""Partitioned TTO benchmark metrics."""

import math

import torch

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import MassPrecisionRecallBatched, PeptideLevenshtein, PeptideRecovery


def _metric_inputs(
    rows: list[dict],
    predictions: dict[int, torch.Tensor],
    targets: dict[int, torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    prediction_tokens = [predictions[row["spec_idx"]] for row in rows]
    target_tokens = [targets[row["spec_idx"]] for row in rows]
    confidences = torch.tensor([row["score"] for row in rows], dtype=torch.float32)
    return prediction_tokens, target_tokens, confidences


def _mass_metrics(
    rows: list[dict],
    predictions: dict[int, torch.Tensor],
    targets: dict[int, torch.Tensor],
    alphabet: Alphabet,
    *,
    threshold: float,
) -> dict[str, float]:
    if not rows:
        return {"aa_prec": 0.0, "aa_recall": 0.0, "pep_recall": 0.0, "pep_precision": 0.0}
    prediction_tokens, target_tokens, confidences = _metric_inputs(rows, predictions, targets)
    max_len = max(tokens.numel() for tokens in [*prediction_tokens, *target_tokens])
    metric = MassPrecisionRecallBatched(
        alphabet=alphabet,
        threshold=threshold,
        max_len=max_len,
    )
    metric.update(
        prediction_tokens,
        target_tokens,
        prec_mz=torch.zeros(len(rows)),
        prec_charge=torch.ones(len(rows), dtype=torch.long),
        conf=confidences,
    )
    values = metric.compute()
    return {name: float(value) for name, value in values.items()}


def _selection_metrics(
    rows: list[dict],
    selected: list[dict],
    predictions: dict[int, torch.Tensor],
    targets: dict[int, torch.Tensor],
    alphabet: Alphabet,
) -> dict[str, float]:
    if not selected:
        return {"precision": 0.0, "recall": 0.0, "correct_count": 0.0}
    selected_metrics = _mass_metrics(selected, predictions, targets, alphabet, threshold=0.0)
    correct = selected_metrics["pep_recall"] * len(selected)
    return {
        "precision": selected_metrics["pep_precision"],
        "recall": correct / len(rows) if rows else 0.0,
        "correct_count": correct,
    }


def _compute_partition_metrics(
    rows: list[dict],
    predictions: dict[int, torch.Tensor],
    targets: dict[int, torch.Tensor],
    alphabet: Alphabet,
) -> dict[str, float]:
    """Compute TTO metrics with the repository's standard peptide metrics."""
    if not rows:
        return {
            "total_count": 0.0,
            "peptide_recovery": 0.0,
            "aa_precision": 0.0,
            "aa_recall": 0.0,
            "mean_edit_distance": 0.0,
            **{
                f"{prefix}_{name}": 0.0
                for prefix in ("score_0.9", "top_5pct", "top_10pct")
                for name in ("precision", "recall", "selected_count", "correct_count")
            },
        }

    cutoff = [row for row in rows if row["score"] >= 0.9]
    ordered = sorted(rows, key=lambda row: (-row["score"], row["spec_idx"]))
    top5 = ordered[: math.ceil(0.05 * len(ordered))]
    top10 = ordered[: math.ceil(0.10 * len(ordered))]
    mass_metrics = _mass_metrics(rows, predictions, targets, alphabet, threshold=0.0)
    prediction_tokens, target_tokens, _confidences = _metric_inputs(rows, predictions, targets)
    peptide_recovery = PeptideRecovery(alphabet=alphabet)
    peptide_recovery.update(prediction_tokens, target_tokens)
    edit_distance = PeptideLevenshtein(alphabet=alphabet)
    edit_distance.update(prediction_tokens, target_tokens)
    result = {
        "total_count": float(len(rows)),
        "peptide_recovery": float(peptide_recovery.compute()),
        "aa_precision": mass_metrics["aa_prec"],
        "aa_recall": mass_metrics["aa_recall"],
        "mean_edit_distance": float(edit_distance.compute()),
    }
    for prefix, selected in (("score_0.9", cutoff), ("top_5pct", top5), ("top_10pct", top10)):
        selection = _selection_metrics(rows, selected, predictions, targets, alphabet)
        result.update(
            {
                f"{prefix}_precision": selection["precision"],
                f"{prefix}_recall": selection["recall"],
                f"{prefix}_correct_count": selection["correct_count"],
            }
        )
        result[f"{prefix}_selected_count"] = float(len(selected))
    return result


def partition_metrics(  # noqa: PLR0913
    rows: list[dict],
    predictions: dict[int, torch.Tensor],
    targets: dict[int, torch.Tensor],
    eligible_pool: set[int],
    support: set[int],
    alphabet: Alphabet,
) -> dict[str, dict[str, float]]:
    """Report primary non-eligible, support, and full-run partitions."""
    evaluated = [row for row in rows if row["spec_idx"] in targets]
    return {
        "primary_non_support_pool": _compute_partition_metrics(
            [row for row in evaluated if row["spec_idx"] not in eligible_pool],
            predictions,
            targets,
            alphabet,
        ),
        "support": _compute_partition_metrics(
            [row for row in evaluated if row["spec_idx"] in support],
            predictions,
            targets,
            alphabet,
        ),
        "full_run": _compute_partition_metrics(evaluated, predictions, targets, alphabet),
    }
