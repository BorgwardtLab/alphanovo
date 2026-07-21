"""Direct checkpoint fine-tuning on FASTA-resolved pseudo-labels."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from loguru import logger
from torch import Tensor

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.optimizers import MuonConfig, build_optimizer
from alphanovo.tto.optimization import pseudo_label_loss


@dataclass(frozen=True)
class FullFineTuneConfig:
    """Hyperparameters for one direct checkpoint fine-tuning run.

    Parameters
    ----------
    muon_learning_rate : float
        Learning rate for hidden-layer matrix parameters.
    adamw_learning_rate : float
        Learning rate for the AdamW fallback parameter group.
    updates : int
        Exact number of optimizer updates.
    loss_variant : {"ce_composition", "full"}
        Pseudo-label objective to optimize.
    batch_size : int
        Effective number of spectra per optimizer update.
    micro_batch_size : int or None
        Spectra per forward/backward pass. Defaults to ``batch_size``.
    gradient_accumulation_steps : int
        Backward passes accumulated into each optimizer update.
    seed : int
        Batch-order and dropout seed.
    gradient_clip_norm : float
        Maximum global gradient norm.
    muon_momentum : float
        Muon momentum, fixed at 0.95 for the pilot.
    muon_nesterov : bool
        Whether Muon uses Nesterov momentum.
    muon_ns_steps : int
        Newton-Schulz iterations per Muon update.
    muon_adjust_lr_fn : str
        Muon per-matrix learning-rate adjustment.
    muon_weight_decay : float
        Muon weight decay, fixed at zero for the pilot.
    adamw_weight_decay : float
        AdamW weight decay, fixed at zero for the pilot.
    """

    muon_learning_rate: float
    adamw_learning_rate: float
    updates: int
    loss_variant: Literal["ce_composition", "full"]
    batch_size: int = 64
    micro_batch_size: int | None = None
    gradient_accumulation_steps: int = 1
    seed: int = 0
    gradient_clip_norm: float = 1.0
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"
    muon_weight_decay: float = 0.0
    adamw_weight_decay: float = 0.0

    def __post_init__(self) -> None:
        micro_batch_size = self.batch_size if self.micro_batch_size is None else self.micro_batch_size
        object.__setattr__(self, "micro_batch_size", micro_batch_size)
        if self.updates < 0:
            raise ValueError("updates must be non-negative.")
        if self.batch_size <= 0 or micro_batch_size <= 0:
            raise ValueError("batch sizes must be positive.")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")
        if micro_batch_size * self.gradient_accumulation_steps != self.batch_size:
            raise ValueError("micro_batch_size * gradient_accumulation_steps must equal batch_size.")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive.")

    def to_dict(self) -> dict:
        """Serialize resolved full-fine-tuning settings."""
        return asdict(self)


@dataclass(frozen=True)
class FullFineTuneResult:
    """Optimization trajectory and parameter diagnostics.

    Parameters
    ----------
    losses : tuple[float, ...]
        Mean pseudo-label loss for each optimizer update.
    gradient_norms : tuple[dict[str, float], ...]
        Pre-clipping global and component gradient norms per update.
    parameter_delta_norms : dict[str, float]
        Global and component norms relative to checkpoint weights.
    gradient_parameter_tensors : int
        Unique parameter tensors that received a gradient.
    gradient_parameter_elements : int
        Scalar parameter elements contained in those tensors.
    gradient_parameter_tensors_by_group : dict[str, int]
        Gradient-bearing tensor counts for encoder, decoder, and heads.
    gradient_parameter_elements_by_group : dict[str, int]
        Gradient-bearing element counts for encoder, decoder, and heads.
    optimizer_updates : int
        Completed optimizer updates.
    spectra_consumed : int
        Spectra consumed across all micro-batches.
    """

    losses: tuple[float, ...]
    gradient_norms: tuple[dict[str, float], ...]
    parameter_delta_norms: dict[str, float]
    gradient_parameter_tensors: int
    gradient_parameter_elements: int
    gradient_parameter_tensors_by_group: dict[str, int]
    gradient_parameter_elements_by_group: dict[str, int]
    optimizer_updates: int
    spectra_consumed: int


def _parameter_group(name: str) -> str:
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith("decoder."):
        return "decoder"
    return "heads"


def _group_norms(named_tensors: list[tuple[str, Tensor]]) -> dict[str, float]:
    squared = {"global": 0.0, "encoder": 0.0, "decoder": 0.0, "heads": 0.0}
    for name, tensor in named_tensors:
        value = float(torch.linalg.vector_norm(tensor.detach().float()).cpu())
        squared["global"] += value**2
        squared[_parameter_group(name)] += value**2
    return {name: value**0.5 for name, value in squared.items()}


def _parameter_delta_norms(model: AlphaNovo, initial: dict[str, Tensor]) -> dict[str, float]:
    deltas = [(name, parameter.detach().cpu() - initial[name]) for name, parameter in model.named_parameters()]
    return _group_norms(deltas)


def _validate_finite_gradients(model: AlphaNovo, update: int) -> list[tuple[str, Tensor]]:
    gradients: list[tuple[str, Tensor]] = []
    non_finite: list[str] = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradients.append((name, parameter.grad))
        if not torch.isfinite(parameter.grad).all():
            non_finite.append(name)
    if non_finite:
        raise FloatingPointError(f"Non-finite gradients at update {update}: {non_finite[:10]}")
    return gradients


def build_full_finetune_optimizer(model: AlphaNovo, config: FullFineTuneConfig) -> torch.optim.Optimizer:
    """Build a fresh zero-decay combined Muon/AdamW optimizer.

    Parameters
    ----------
    model : AlphaNovo
        Fully trainable checkpoint model.
    config : FullFineTuneConfig
        Paired learning rates and fixed Muon settings.

    Returns
    -------
    torch.optim.Optimizer
        Fresh combined optimizer with Muon and AdamW parameter groups.
    """
    return build_optimizer(
        model,
        MuonConfig(
            lr=config.muon_learning_rate,
            momentum=config.muon_momentum,
            nesterov=config.muon_nesterov,
            ns_steps=config.muon_ns_steps,
            weight_decay=config.muon_weight_decay,
            adjust_lr_fn=config.muon_adjust_lr_fn,
            adamw_lr=config.adamw_learning_rate,
            adamw_weight_decay=config.adamw_weight_decay,
        ),
    )


def load_full_finetune_state(
    model: AlphaNovo,
    path: Path,
    device: torch.device,
) -> None:
    """Strict-load a saved full-model state and enter evaluation mode.

    Parameters
    ----------
    model : AlphaNovo
        Fresh checkpoint architecture to populate.
    path : pathlib.Path
        Saved full state dictionary.
    device : torch.device
        Device used while loading the state.
    """
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()


def fine_tune_full_model(  # noqa: C901, PLR0915
    model: AlphaNovo,
    batches: list[tuple[BatchDict, Tensor]],
    config: FullFineTuneConfig,
    *,
    checkpoint_updates: tuple[int, ...] = (),
    checkpoint_writer: Callable[[int, FullFineTuneResult], None] | None = None,
) -> FullFineTuneResult:
    """Fine-tune every checkpoint parameter for an exact update budget.

    The model enters training mode for optimization, enabling its configured
    dropout and token dropout, and returns to evaluation mode before returning.
    A fresh combined Muon/AdamW optimizer is created without scheduler or
    checkpoint optimizer state.

    Parameters
    ----------
    model : AlphaNovo
        Loaded checkpoint model.
    batches : list[tuple[BatchDict, torch.Tensor]]
        Seeded, injection-balanced pseudo-label micro-batches.
    config : FullFineTuneConfig
        Fine-tuning and optimizer settings.
    checkpoint_updates : tuple[int, ...]
        One-based optimizer updates at which to persist the current model.
    checkpoint_writer : callable or None
        Lightweight writer receiving the completed update count and trajectory
        prefix. The model is in evaluation mode while the writer runs. Writers
        must only persist state and metadata; dataset inference belongs in a
        separate job using the standard inference entry point.

    Returns
    -------
    FullFineTuneResult
        Loss, gradient, parameter-delta, and update-count diagnostics.
    """
    if config.updates > 0 and not batches:
        raise ValueError("Full fine-tuning requires at least one pseudo-label batch.")
    if bool(checkpoint_updates) != (checkpoint_writer is not None):
        raise ValueError("checkpoint_updates and checkpoint_writer must be provided together.")
    if tuple(sorted(set(checkpoint_updates))) != checkpoint_updates:
        raise ValueError("checkpoint_updates must be unique and strictly increasing.")
    if any(update <= 0 or update > config.updates for update in checkpoint_updates):
        raise ValueError("checkpoint_updates must lie within the configured update budget.")

    for parameter in model.parameters():
        parameter.requires_grad = True
    initial = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    optimizer = build_full_finetune_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(len(batches), generator=generator).tolist() if batches else []
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    losses: list[float] = []
    gradient_norms: list[dict[str, float]] = []
    gradient_parameter_names: set[str] = set()
    spectra_consumed = 0
    parameter_device = next(model.parameters()).device
    rng_devices = [] if parameter_device.type == "cpu" else [parameter_device]
    model.train()
    try:
        for update in range(config.updates):
            optimizer.zero_grad(set_to_none=True)
            update_loss = 0.0
            for accumulation_index in range(config.gradient_accumulation_steps):
                order_index = update * config.gradient_accumulation_steps + accumulation_index
                batch, confidence = batches[order[order_index % len(order)]]
                batch_spectra = int(batch["spectra"].shape[0])
                if batch_spectra != config.micro_batch_size:
                    raise ValueError(f"Expected micro-batch size {config.micro_batch_size}, got {batch_spectra}.")
                loss = pseudo_label_loss(model, batch, confidence, config.loss_variant)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite full-fine-tuning loss at update {update}: {loss.item()}")
                (loss / config.gradient_accumulation_steps).backward()
                update_loss += float(loss.detach().cpu()) / config.gradient_accumulation_steps
                spectra_consumed += batch_spectra

            gradients = _validate_finite_gradients(model, update)
            gradient_parameter_names.update(name for name, _gradient in gradients)
            gradient_norm = _group_norms(gradients)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.gradient_clip_norm,
                error_if_nonfinite=True,
            )
            optimizer.step()
            losses.append(update_loss)
            gradient_norms.append(gradient_norm)
            logger.info(
                f"full fine-tune update {update + 1}/{config.updates} loss={update_loss:.4f} "
                f"gradient_norm={gradient_norm['global']:.4f}"
            )
            completed_updates = update + 1
            if completed_updates in checkpoint_updates:
                with torch.random.fork_rng(devices=rng_devices):
                    model.eval()
                    checkpoint_writer(
                        completed_updates,
                        _checkpoint_result(
                            model,
                            initial,
                            losses,
                            gradient_norms,
                            gradient_parameter_names,
                            spectra_consumed,
                        ),
                    )
                model.train()
    finally:
        model.eval()

    return _checkpoint_result(
        model,
        initial,
        losses,
        gradient_norms,
        gradient_parameter_names,
        spectra_consumed,
    )


def _checkpoint_result(  # noqa: PLR0913
    model: AlphaNovo,
    initial: dict[str, Tensor],
    losses: list[float],
    gradient_norms: list[dict[str, float]],
    gradient_parameter_names: set[str],
    spectra_consumed: int,
) -> FullFineTuneResult:
    tensors_by_group = {"encoder": 0, "decoder": 0, "heads": 0}
    elements_by_group = {"encoder": 0, "decoder": 0, "heads": 0}
    parameters = dict(model.named_parameters())
    for name in gradient_parameter_names:
        group = _parameter_group(name)
        tensors_by_group[group] += 1
        elements_by_group[group] += parameters[name].numel()
    return FullFineTuneResult(
        losses=tuple(losses),
        gradient_norms=tuple(gradient_norms),
        parameter_delta_norms=_parameter_delta_norms(model, initial),
        gradient_parameter_tensors=len(gradient_parameter_names),
        gradient_parameter_elements=sum(parameters[name].numel() for name in gradient_parameter_names),
        gradient_parameter_tensors_by_group=tensors_by_group,
        gradient_parameter_elements_by_group=elements_by_group,
        optimizer_updates=len(losses),
        spectra_consumed=spectra_consumed,
    )
