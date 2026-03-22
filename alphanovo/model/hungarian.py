"""Hungarian matching and detection loss for precursor detection."""

import torch
import torch.nn.functional as F  # noqa: N812
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from alphanovo.model.hl_gauss import hl_gauss_expectation, hl_gauss_loss, hl_gauss_target


def build_cost_matrix(  # noqa: PLR0913
    pred_mz_logits: Tensor,
    pred_charge_logits: Tensor,
    pred_conf: Tensor,
    gt_mz: Tensor,
    gt_charge: Tensor,
    bin_centers: Tensor,
    mz_weight: float = 1.0,
    charge_weight: float = 1.0,
    conf_weight: float = 1.0,
) -> Tensor:
    """Build a cost matrix for Hungarian matching.

    Parameters
    ----------
    pred_mz_logits : Tensor
        Predicted m/z logits of shape ``(B, K, n_bins)``.
    pred_charge_logits : Tensor
        Predicted charge logits of shape ``(B, K, max_charge)``.
    pred_conf : Tensor
        Predicted confidence of shape ``(B, K)``.
    gt_mz : Tensor
        Ground-truth precursor m/z of shape ``(B, N_gt)``.
    gt_charge : Tensor
        Ground-truth charge of shape ``(B, N_gt)``.
    bin_centers : Tensor
        Bin centres of shape ``(n_bins,)``.
    mz_weight : float
        Weight for the m/z cost term.
    charge_weight : float
        Weight for the charge cost term.
    conf_weight : float
        Weight for the confidence cost term.

    Returns
    -------
    Tensor
        Cost matrix of shape ``(B, K, N_gt)``.
    """
    pred_mz = hl_gauss_expectation(pred_mz_logits, bin_centers)
    mz_cost = (pred_mz.unsqueeze(-1) - gt_mz.unsqueeze(1)).abs()

    charge_log_probs = F.log_softmax(pred_charge_logits, dim=-1)
    gt_charge_idx = (gt_charge.long() - 1).clamp(0, pred_charge_logits.shape[-1] - 1)
    charge_cost = -charge_log_probs.gather(
        dim=-1,
        index=gt_charge_idx.unsqueeze(1).expand(-1, pred_charge_logits.shape[1], -1),
    )

    conf_cost = -torch.log(pred_conf.unsqueeze(-1) + 1e-8).expand_as(mz_cost)

    return mz_weight * mz_cost + charge_weight * charge_cost + conf_weight * conf_cost


def hungarian_match(cost_matrix: Tensor) -> list[tuple[Tensor, Tensor]]:
    """Run Hungarian matching per batch element.

    Parameters
    ----------
    cost_matrix : Tensor
        Cost matrix of shape ``(B, K, N_gt)``.

    Returns
    -------
    list[tuple[Tensor, Tensor]]
        Per-batch ``(pred_indices, gt_indices)`` as tensors on the
        original device.
    """
    device = cost_matrix.device
    cost_np = cost_matrix.detach().cpu().numpy()
    matches = []
    for b in range(cost_np.shape[0]):
        row_ind, col_ind = linear_sum_assignment(cost_np[b])
        matches.append(
            (
                torch.tensor(row_ind, dtype=torch.long, device=device),
                torch.tensor(col_ind, dtype=torch.long, device=device),
            )
        )
    return matches


def compute_detection_loss(  # noqa: PLR0913
    predictions: dict[str, Tensor],
    gt_mz: Tensor,
    gt_charge: Tensor,
    match_indices: list[tuple[Tensor, Tensor]],
    bin_edges: Tensor,
    sigma: float = 5.0,
    no_object_weight: float = 0.1,
) -> dict[str, Tensor]:
    """Compute detection losses for matched and unmatched queries.

    Parameters
    ----------
    predictions : dict[str, Tensor]
        Output from :class:`PrecursorDetectionHead`.
    gt_mz : Tensor
        Ground-truth precursor m/z of shape ``(B, N_gt)``.
    gt_charge : Tensor
        Ground-truth charge of shape ``(B, N_gt)``.
    match_indices : list[tuple[Tensor, Tensor]]
        Hungarian match results from :func:`hungarian_match`.
    bin_edges : Tensor
        Bin edges for HL-Gauss targets.
    sigma : float
        Gaussian sigma for HL-Gauss m/z targets.
    no_object_weight : float
        Weight for unmatched confidence loss.

    Returns
    -------
    dict[str, Tensor]
        ``{"mz_loss", "charge_loss", "confidence_loss"}``, all scalar.
    """
    device = predictions["mz_logits"].device
    b, k = predictions["mz_logits"].shape[:2]

    mz_losses = []
    charge_losses = []
    matched_conf_losses = []
    unmatched_conf_losses = []

    for i in range(b):
        pred_idx, gt_idx = match_indices[i]

        if pred_idx.numel() > 0:
            matched_mz_logits = predictions["mz_logits"][i, pred_idx]
            matched_gt_mz = gt_mz[i, gt_idx]
            targets = hl_gauss_target(matched_gt_mz, bin_edges, sigma)
            mz_losses.append(hl_gauss_loss(matched_mz_logits, targets))

            matched_charge_logits = predictions["charge_logits"][i, pred_idx]
            gt_charge_idx = (gt_charge[i, gt_idx].long() - 1).clamp(0, predictions["charge_logits"].shape[-1] - 1)
            charge_losses.append(F.cross_entropy(matched_charge_logits, gt_charge_idx))

            matched_conf = predictions["confidence"][i, pred_idx]
            matched_conf_losses.append(
                F.binary_cross_entropy(
                    matched_conf,
                    torch.ones_like(matched_conf),
                )
            )

        unmatched_mask = torch.ones(k, dtype=torch.bool, device=device)
        if pred_idx.numel() > 0:
            unmatched_mask[pred_idx] = False
        if unmatched_mask.any():
            unmatched_conf = predictions["confidence"][i, unmatched_mask]
            unmatched_conf_losses.append(
                F.binary_cross_entropy(
                    unmatched_conf,
                    torch.zeros_like(unmatched_conf),
                )
            )

    def _safe_mean(losses: list[Tensor]) -> Tensor:
        if losses:
            return torch.stack(losses).mean()
        return torch.tensor(0.0, device=device, requires_grad=True)

    return {
        "mz_loss": _safe_mean(mz_losses),
        "charge_loss": _safe_mean(charge_losses),
        "confidence_loss": (_safe_mean(matched_conf_losses) + no_object_weight * _safe_mean(unmatched_conf_losses)),
    }
