"""Manual episodic run-adapter optimization."""

from dataclasses import asdict, dataclass
from typing import Literal

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from loguru import logger
from torch import Tensor

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.run_adapter import RunAdapter


@dataclass(frozen=True)
class AdaptationConfig:
    """Hyperparameters for one episodic adaptation."""

    learning_rate: float = 1e-2
    steps: int = 50
    l2_coefficient: float = 1e-3
    batch_size: int = 64
    loss_variant: Literal["ce_composition", "full"] = "full"
    seed: int = 0
    gradient_clip_norm: float = 1.0

    def to_dict(self) -> dict:
        """Serialize resolved adaptation settings."""
        return asdict(self)


@dataclass(frozen=True)
class AdaptationResult:
    """Optimization summary."""

    skipped: bool
    reason: str | None
    losses: tuple[float, ...]
    encoder_norm: float
    decoder_norm: float


def pseudo_label_loss(
    model: AlphaNovo,
    batch: BatchDict,
    confidence: Tensor,
    loss_variant: Literal["ce_composition", "full"],
    adapter: RunAdapter | None = None,
) -> Tensor:
    """Compute the confidence-weighted pseudo-label objective.

    Parameters
    ----------
    model : AlphaNovo
        Model whose checkpoint heads define the objective.
    batch : BatchDict
        Projected pseudo-label batch.
    confidence : torch.Tensor
        Original prediction confidence for each example.
    loss_variant : {"ce_composition", "full"}
        Auxiliary losses to retain alongside token cross-entropy.
    adapter : RunAdapter or None, optional
        External vector adapter. Full-model fine-tuning passes ``None``.

    Returns
    -------
    torch.Tensor
        Scalar pseudo-label objective.
    """
    gt_tokens = batch["gt_tokens"]
    if gt_tokens is None:
        raise ValueError("Adaptation batches require projected gt_tokens.")

    encoder_shift = None if adapter is None else adapter.encoder_shift
    decoder_shift = None if adapter is None else adapter.decoder_shift
    context = model._get_context(batch)
    encoder_output = model.encoder(
        batch["spectra"],
        precursors=batch["precursors"],
        context=context,
        peak_features=batch.get("peak_features"),
        encoder_shift=encoder_shift,
    )
    use_aux = model._multi_objective_enabled
    if loss_variant == "full" and not use_aux:
        raise ValueError("The checkpoint does not contain the required multi-objective heads.")

    frag_cfg = model._multi_objective_config["fragment_annotation"] if use_aux else {}
    if loss_variant == "full" and (not frag_cfg["enabled"] or not frag_cfg["retrieval_enabled"]):
        raise ValueError("Full adaptation requires trained fragment annotation and retrieval heads.")
    need_retrieval = loss_variant == "full"
    comp_cfg = model._multi_objective_config["composition"] if use_aux else {}
    need_composition = comp_cfg.get("enabled", False)
    if not need_composition:
        raise ValueError("The checkpoint does not contain the required composition head.")

    decoder_output = model.decoder(
        gt_tokens,
        batch["precursors"],
        encoder_output.last_hidden_state,
        encoder_output.attention_mask,
        encoder_output.encoder_mz,
        context=context,
        packed_encoder=encoder_output.packed_encoder,
        decoder_shift=decoder_shift,
        return_aux_cache=need_retrieval or need_composition,
    )
    targets = gt_tokens
    logits = decoder_output.logits[:, :-1, :]
    token_loss = F.cross_entropy(
        einops.rearrange(logits, "b t v -> (b t) v"),
        einops.rearrange(targets, "b t -> (b t)"),
        ignore_index=model.padding_idx,
        label_smoothing=model.train_label_smoothing,
        reduction="none",
    ).view(targets.shape)
    mask = targets != model.padding_idx
    per_sample = (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    weights = confidence.to(per_sample).clamp_min(0)
    ce_loss = (per_sample * weights).sum() / weights.sum().clamp_min(torch.finfo(per_sample.dtype).eps)

    aux_losses, _metrics = model._compute_multi_objective_losses(
        batch,
        encoder_output.last_hidden_state,
        encoder_output.attention_mask,
        encoder_output.encoder_mz,
        gt_tokens,
        batch["precursors"],
        decoder_output.aux,
    )
    if loss_variant == "ce_composition":
        aux_losses = {"composition": aux_losses["composition"]}
    confidence_scale = weights.mean()
    aux_losses = {name: loss * confidence_scale for name, loss in aux_losses.items()}
    objective = model._combine_losses(ce_loss, aux_losses)
    breakdown = " ".join(f"{name}={loss.detach().item():.4f}" for name, loss in aux_losses.items())
    logger.info(f"[pseudo-label] loss={objective.detach().item():.4f} ce={ce_loss.detach().item():.4f} {breakdown}")
    return objective


def _adaptation_loss(
    model: AlphaNovo,
    adapter: RunAdapter,
    batch: BatchDict,
    confidence: Tensor,
    config: AdaptationConfig,
) -> Tensor:
    objective = pseudo_label_loss(model, batch, confidence, config.loss_variant, adapter)
    anchor = config.l2_coefficient * adapter.anchor_loss()
    total = objective + anchor
    logger.info(f"[adapt] loss={total.detach().item():.4f} anchor={anchor.detach().item():.4f}")
    return total


def adapt_run(
    model: AlphaNovo,
    adapter: RunAdapter,
    batches: list[tuple[BatchDict, Tensor]],
    config: AdaptationConfig,
) -> AdaptationResult:
    """Optimize only an external run adapter while the checkpoint stays frozen."""
    adapter.reset_parameters()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in adapter.parameters():
        parameter.requires_grad = True
    if not batches:
        return AdaptationResult(
            skipped=True,
            reason="no qualifying pseudo-labels",
            losses=(),
            encoder_norm=0.0,
            decoder_norm=0.0,
        )

    device = next(model.parameters()).device
    adapter.to(device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(len(batches), generator=generator).tolist()
    losses: list[float] = []
    logger.info(
        f"Adapting run adapter: steps={config.steps} lr={config.learning_rate} "
        f"loss_variant={config.loss_variant} support_batches={len(batches)}"
    )

    for step in range(config.steps):
        batch, confidence = batches[order[step % len(order)]]
        optimizer.zero_grad(set_to_none=True)
        loss = _adaptation_loss(model, adapter, batch, confidence, config)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite adaptation loss at step {step}: {loss.item()}")
        loss.backward()
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise RuntimeError("Checkpoint parameter received a gradient during adaptation.")
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), config.gradient_clip_norm)
        optimizer.step()
        loss_value = float(loss.detach().cpu())
        losses.append(loss_value)
        encoder_norm = float(adapter.encoder_shift.detach().norm().cpu())
        decoder_norm = float(adapter.decoder_shift.detach().norm().cpu())
        logger.info(
            f"adapt step {step + 1}/{config.steps} loss={loss_value:.4f} "
            f"enc_norm={encoder_norm:.4f} dec_norm={decoder_norm:.4f}"
        )

    return AdaptationResult(
        skipped=False,
        reason=None,
        losses=tuple(losses),
        encoder_norm=float(adapter.encoder_shift.detach().norm().cpu()),
        decoder_norm=float(adapter.decoder_shift.detach().norm().cpu()),
    )
