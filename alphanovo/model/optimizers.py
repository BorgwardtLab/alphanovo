"""Optimizer configuration and factory for AlphaNovo.

Provides config dataclasses (``AdamWConfig``, ``MuonConfig``), a parameter
classifier for Muon's two-group split, and a factory function that builds the
right optimizer from an opaque config object.
"""

from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from typing import overload, override

import torch
from loguru import logger
from torch import nn

from alphanovo.model import acceleration

type Closure = Callable[[], float]
type StateValue = dict[str, object]
type ParamGroup = dict[str, object]


@dataclass
class AdamWConfig:
    """Configuration for the AdamW optimizer.

    Parameters
    ----------
    lr : float
        Learning rate.
    betas : tuple[float, float]
        Coefficients for computing running averages of gradient and its square.
    eps : float
        Term added to the denominator for numerical stability.
    weight_decay : float
        Weight decay (L2 penalty).
    amsgrad : bool
        Whether to use the AMSGrad variant.
    """

    lr: float = 5e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 1e-5
    amsgrad: bool = False

    def checkpoint_lr_targets(self) -> dict[str, float]:
        """Return checkpoint LR targets keyed by optimizer group name.

        Returns
        -------
        dict[str, float]
            Mapping from optimizer-group label to target learning rate.
        """
        return {"adamw": self.lr}

    def scheduler_base_lrs(self) -> list[float]:
        """Return scheduler base learning rates in param-group order.

        Returns
        -------
        list[float]
            Base learning rates for the scheduler state.
        """
        return [self.lr]


@dataclass
class MuonConfig:
    """Configuration for the Muon optimizer with AdamW fallback group.

    Muon is applied to hidden-layer weight matrices (>=2D tensors in
    transformer layers). All other parameters (embeddings, biases,
    LayerNorm, output head) use AdamW via Muon's built-in param group.

    Parameters
    ----------
    lr : float
        Learning rate for the Muon group.
    momentum : float
        Momentum factor for Muon.
    nesterov : bool
        Whether to use Nesterov momentum.
    ns_steps : int
        Number of Newton-Schulz steps for orthogonalisation.
    weight_decay : float
        Weight decay for the Muon group.
    adjust_lr_fn : str or None
        Per-parameter LR scaling strategy passed to ``torch.optim.Muon``.
        ``"original"`` uses KellerJordan's ``sqrt(max(1, fan_out/fan_in))``.
        ``"match_rms_adamw"`` uses Moonlight's ``0.2*sqrt(max(d_out, d_in))``
        which RMS-matches Muon updates to AdamW, allowing reuse of AdamW-scale
        learning rates. ``None`` disables per-parameter scaling.
    adamw_lr : float
        Learning rate for the AdamW fallback group.
    adamw_betas : tuple[float, float]
        Beta coefficients for the AdamW fallback group.
    adamw_eps : float
        Epsilon for the AdamW fallback group.
    adamw_weight_decay : float
        Weight decay for the AdamW fallback group.
    """

    lr: float = 0.02
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    weight_decay: float = 0.01
    adjust_lr_fn: str | None = None

    adamw_lr: float = 3e-4
    adamw_betas: tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 1e-5

    def checkpoint_lr_targets(self) -> dict[str, float]:
        """Return checkpoint LR targets keyed by optimizer group name.

        Returns
        -------
        dict[str, float]
            Mapping from optimizer-group label to target learning rate.
        """
        return {"muon": self.lr, "adamw": self.adamw_lr}

    def scheduler_base_lrs(self) -> list[float]:
        """Return scheduler base learning rates in param-group order.

        Returns
        -------
        list[float]
            Base learning rates for the scheduler state.
        """
        return [self.lr, self.adamw_lr]


type OptimizerConfig = AdamWConfig | MuonConfig


def _unwrap_ddp(model: nn.Module):  # noqa: ANN202
    """Unwrap a ``DistributedDataParallel``-wrapped model to its underlying module.

    The return type is left unannotated on purpose: annotating it as ``nn.Module``
    would widen ``model.module`` (resolved through ``nn.Module.__getattr__``) to
    ``Tensor | Module`` at every call site, which then fails static analysis of
    downstream attribute access (e.g. ``unwrapped.decoders``) that is otherwise
    narrowed correctly when the ``hasattr`` guard stays inline.
    """
    return model.module if hasattr(model, "module") else model


def _unwrap_compiled(module: nn.Module):  # noqa: ANN202
    """Unwrap a ``torch.compile``-wrapped module to its original module.

    See :func:`_unwrap_ddp` for why the return type is left unannotated.
    """
    return module._orig_mod if hasattr(module, "_orig_mod") else module


def _decoder_precursor_projection_weights(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield each decoder's optional precursor projection weight."""
    unwrapped_model = _unwrap_ddp(model)
    for decoder in unwrapped_model.decoders.values():
        active_decoder = _unwrap_compiled(decoder)
        if active_decoder.precursor_projection is not None:
            yield active_decoder.precursor_projection.weight


def classify_parameters_for_muon(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Classify model parameters into Muon and AdamW groups.

    The Muon group contains ``nn.Linear`` weight matrices (>=2D) that live
    inside ``encoder.layers`` or either direction in ``decoders``, plus
    each decoder's ``precursor_projection.weight`` when it exists. Everything
    else (biases, LayerNorm, embeddings, output head, peak encoder, etc.) goes
    into the AdamW group.

    Parameters
    ----------
    model : nn.Module
        The full AlphaNovo model.

    Returns
    -------
    muon_params : list[nn.Parameter]
        Parameters to be optimised with Muon.
    adamw_params : list[nn.Parameter]
        Parameters to be optimised with AdamW.
    """
    unwrapped_model = _unwrap_ddp(model)
    layer_prefixes = ("encoder.layers", *(f"decoders.{direction}.layers" for direction in unwrapped_model.decoders))
    normalized_modules = (
        (
            module_name.removeprefix("module.").replace("._orig_mod", ""),
            module,
        )
        for module_name, module in model.named_modules()
    )
    layer_linear_weights = (
        module.weight
        for name, module in normalized_modules
        if name.startswith(layer_prefixes) and isinstance(module, nn.Linear)
    )

    muon_param_ids: set[int] = set()
    muon_params: list[nn.Parameter] = []
    for param in layer_linear_weights:
        param_id = id(param)
        if param.dim() < 2 or param_id in muon_param_ids:
            continue
        muon_param_ids.add(param_id)
        muon_params.append(param)

    for precursor_param in _decoder_precursor_projection_weights(model):
        if id(precursor_param) not in muon_param_ids:
            muon_param_ids.add(id(precursor_param))
            muon_params.append(precursor_param)

    # Catch silent misconfiguration: if the model renames encoder/decoder layers,
    # the prefix filter above would match nothing and all params go to AdamW.
    if not muon_params:
        raise RuntimeError(
            "No parameters matched the Muon group. Check that the model has "
            "'encoder.layers' and/or 'decoders.<direction>.layers' submodules."
        )

    adamw_param_ids: set[int] = set()
    adamw_params: list[nn.Parameter] = []
    for param in model.parameters():
        param_id = id(param)
        if param.requires_grad and param_id not in muon_param_ids and param_id not in adamw_param_ids:
            adamw_param_ids.add(param_id)
            adamw_params.append(param)

    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    classified_ids = muon_param_ids | adamw_param_ids
    if classified_ids != trainable_ids:
        missing = trainable_ids - classified_ids
        raise RuntimeError(
            f"Parameter classification incomplete: {len(missing)} trainable parameter(s) not assigned to any group."
        )
    if not muon_param_ids.isdisjoint(adamw_param_ids):
        raise RuntimeError("Muon and AdamW parameter groups overlap.")

    muon_numel = sum(p.numel() for p in muon_params)
    adamw_numel = sum(p.numel() for p in adamw_params)
    logger.info(f"Muon group: {len(muon_params)} tensors, {muon_numel:,} params")
    logger.info(f"AdamW group: {len(adamw_params)} tensors, {adamw_numel:,} params")

    return muon_params, adamw_params


def build_optimizer(
    model: nn.Module,
    config: OptimizerConfig,
    lr_scale: float = 1.0,
) -> torch.optim.Optimizer:
    """Build an optimizer from a config dataclass.

    Parameters
    ----------
    model : nn.Module
        The model whose parameters will be optimised.
    config : OptimizerConfig
        Either an ``AdamWConfig`` or a ``MuonConfig``.
    lr_scale : float
        Multiplicative factor applied to all learning rates (used for
        linear LR scaling with effective batch size).

    Returns
    -------
    torch.optim.Optimizer
        The constructed optimizer.

    Raises
    ------
    TypeError
        If ``config`` is not a recognised config type.
    """
    if isinstance(config, AdamWConfig):
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr * lr_scale,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            amsgrad=config.amsgrad,
        )
        opt.param_groups[0]["name"] = "adamw"
        return opt

    if isinstance(config, MuonConfig):
        muon_params, adamw_params = classify_parameters_for_muon(model)
        muon_kwargs: dict[str, object] = {
            "lr": config.lr * lr_scale,
            "momentum": config.momentum,
            "nesterov": config.nesterov,
            "ns_steps": config.ns_steps,
            "weight_decay": config.weight_decay,
        }
        if config.adjust_lr_fn is not None:
            muon_kwargs["adjust_lr_fn"] = config.adjust_lr_fn
        muon = _GraphMuon if acceleration.enabled() else torch.optim.Muon
        muon_opt = muon(muon_params, **muon_kwargs)
        adamw_opt = torch.optim.AdamW(
            adamw_params,
            lr=config.adamw_lr * lr_scale,
            betas=config.adamw_betas,
            eps=config.adamw_eps,
            weight_decay=config.adamw_weight_decay,
        )
        return CombinedMuonAdamW(muon_opt, adamw_opt)

    raise TypeError(f"Unknown optimizer config type: {type(config)}")


class _GraphMuon(torch.optim.Muon):
    """Replay only the fixed work in PyTorch 2.10 Muon, keeping the scheduled learning rate live."""

    _capture: tuple | None = None

    @overload
    def step(self, closure: None = ...) -> None: ...

    @overload
    def step(self, closure: Closure) -> float: ...

    @torch.no_grad()
    def step(self, closure: Closure | None = None) -> float | None:
        with torch.enable_grad():
            loss = None if closure is None else closure()

        (group,) = self.param_groups
        params, grads, buffers = [], [], []
        self._init_group(group, params, grads, buffers)
        if not params:
            return loss

        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns = group["ns_coefficients"], group["ns_steps"], group["eps"]
        capture = tuple(buf.data_ptr() for buf in buffers), momentum, nesterov, ns
        if capture != self._capture:
            device = torch.device("cuda", torch.cuda.current_device())
            if any(p.device != device for p in params):
                raise ValueError("Muon graph capture requires all parameters on the current GPU.")
            # Creating the first cuBLAS handle during capture invalidates the CUDA stream.
            torch.cuda.current_blas_handle()
            self._gradients = [torch.empty_like(grad) for grad in grads]
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._updates = []
                for grad, buf in zip(self._gradients, buffers, strict=True):
                    buf.lerp_(grad, 1 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf
                    self._updates.append(torch.optim._muon._zeropower_via_newtonschulz(update, *ns))
            self._capture = capture

        torch._foreach_copy_(self._gradients, grads)
        self._graph.replay()
        lr = group["lr"]
        if group["weight_decay"]:
            torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        for p, update in zip(params, self._updates, strict=True):
            p.add_(update, alpha=-torch.optim._muon._adjust_lr(lr, group["adjust_lr_fn"], p.shape))
        return loss


class CombinedMuonAdamW(torch.optim.Optimizer):
    """Thin wrapper that drives a Muon and an AdamW optimizer as one.

    PyTorch's ``torch.optim.Muon`` only accepts 2-D weight matrices.
    Non-matrix parameters (biases, LayerNorm, embeddings, output head) must
    be handled by a separate AdamW. This class presents both as a single
    ``torch.optim.Optimizer`` so that PyTorch-Lightning's LR schedulers,
    gradient clipping, and checkpointing work transparently.

    The combined ``param_groups`` list is ``muon.param_groups + adamw.param_groups``.
    Schedulers that iterate ``self.base_lrs`` (multiplicative factor per group)
    therefore adjust the learning rate of both sub-optimizers correctly.

    Parameters
    ----------
    muon : torch.optim.Optimizer
        Muon optimizer for 2-D hidden-layer weight matrices.
    adamw : torch.optim.Optimizer
        AdamW optimizer for everything else.
    """

    def __init__(
        self,
        muon: torch.optim.Optimizer,
        adamw: torch.optim.Optimizer,
    ) -> None:
        self._muon = muon
        self._adamw = adamw
        muon.param_groups[0]["name"] = "muon"
        adamw.param_groups[0]["name"] = "adamw"

        # Combine param_groups for scheduler/Lightning compatibility.
        # We do NOT call super().__init__() — instead we manually set the
        # attributes that Lightning and LR schedulers expect.
        self.defaults: dict[str, object] = {}
        self.state: _CombinedState = _CombinedState(muon, adamw)
        self.param_groups: list[ParamGroup] = muon.param_groups + adamw.param_groups

    @overload
    def step(self, closure: None = ...) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...
    @override
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Run one optimisation step on both sub-optimizers."""
        loss = self._muon.step(closure)
        self._adamw.step()
        return loss

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        self._muon.zero_grad(set_to_none=set_to_none)
        self._adamw.zero_grad(set_to_none=set_to_none)

    @override
    def state_dict(self) -> dict[str, object]:
        return {
            "muon": self._muon.state_dict(),
            "adamw": self._adamw.state_dict(),
        }

    @override
    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        self._muon.load_state_dict(state_dict["muon"])
        self._adamw.load_state_dict(state_dict["adamw"])
        self._muon.param_groups[0]["name"] = "muon"
        self._adamw.param_groups[0]["name"] = "adamw"
        self.param_groups = self._muon.param_groups + self._adamw.param_groups

    def add_param_group(self, param_group: ParamGroup) -> None:
        raise NotImplementedError(
            "CombinedMuonAdamW does not support add_param_group. Configure groups via MuonConfig."
        )

    def __repr__(self) -> str:
        return f"CombinedMuonAdamW(\n  muon={self._muon},\n  adamw={self._adamw}\n)"


class _CombinedState(MutableMapping[torch.Tensor, StateValue]):
    """Proxy that merges ``optimizer.state`` dicts from two sub-optimizers.

    LR schedulers and Lightning inspect ``optimizer.state`` for things like
    ``step`` counts. This mapping lazily unions the two underlying dicts.

    Uses ``MutableMapping`` instead of ``dict`` because this class has no
    storage of its own — it forwards to ``muon.state`` and ``adamw.state``.
    With ``dict``, any method not explicitly overridden would silently hit
    an empty internal hash table instead of the sub-optimizer states.
    """

    def __init__(self, muon: torch.optim.Optimizer, adamw: torch.optim.Optimizer) -> None:
        self._muon = muon
        self._adamw = adamw
        self._muon_param_ids: set[int] = {id(p) for g in muon.param_groups for p in g["params"]}
        self._adamw_param_ids: set[int] = {id(p) for g in adamw.param_groups for p in g["params"]}

    def __getitem__(self, key: torch.Tensor) -> StateValue:
        if key in self._muon.state:
            return self._muon.state[key]
        if key in self._adamw.state:
            return self._adamw.state[key]
        raise KeyError(f"Parameter {key} not found in state")

    def __setitem__(self, key: torch.Tensor, value: StateValue) -> None:
        if id(key) in self._muon_param_ids:
            self._muon.state[key] = value
        elif id(key) in self._adamw_param_ids:
            self._adamw.state[key] = value
        else:
            raise KeyError(f"Parameter {key} not found in state")

    def __delitem__(self, key: torch.Tensor) -> None:
        if key in self._muon.state:
            del self._muon.state[key]
        elif key in self._adamw.state:
            del self._adamw.state[key]
        else:
            raise KeyError(f"Parameter {key} not found in state")

    def __contains__(self, key: object) -> bool:
        return key in self._muon.state or key in self._adamw.state

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield from self._muon.state
        yield from self._adamw.state

    def __len__(self) -> int:
        return len(self._muon.state) + len(self._adamw.state)
