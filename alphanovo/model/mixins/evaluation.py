"""Mixin for handling distributed evaluation with deduplication."""

import torch
import torch.distributed as dist
import torchmetrics
from loguru import logger
from torch.nn import functional

from alphanovo.model.distributed import all_gather_variable_tensor
from alphanovo.model.outputs import InferenceOutput


class DistributedEvalMixin:
    """Mixin for handling distributed evaluation with deduplication.

    When using drop_last=False in DDP, some samples may be duplicated across
    ranks for padding. This mixin provides methods to:
    1. Store evaluation outputs during steps
    2. Determine sample ownership (first occurrence globally)
    3. Compute metrics only on owned samples to avoid double-counting

    Attributes (to be defined by the using class)
    ----------------------------------------------
    trainer : pl.Trainer
        The PyTorch Lightning trainer.
    device : torch.device
        The device the model is on.

    Notes
    -----
    The using class must initialize:
    - self._val_outputs: list[dict[str, torch.Tensor]] = []
    - self._test_outputs: list[dict[str, torch.Tensor]] = []
    """

    def _store_eval_outputs(
        self,
        outputs_list: list[dict[str, torch.Tensor]],
        output: InferenceOutput,
    ) -> None:
        """Store evaluation outputs for epoch-end deduplication.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            The list to append outputs to (_val_outputs or _test_outputs).
        output : InferenceOutput
            The inference output containing prediction, gt_tokens, precursors,
            conf, and spec_idx.
        """
        assert output.precursors is not None, "precursors required for validation/test outputs"
        outputs_list.append(
            {
                "spec_idx": output.spec_idx.detach().cpu(),
                "prediction": output.prediction.detach().cpu(),
                "gt_tokens": output.gt_tokens.detach().cpu(),
                "prec_mz": output.precursors[:, 2].detach().cpu(),
                "prec_charge": output.precursors[:, 1].detach().cpu(),
                "conf": output.conf.detach().cpu()
                if output.conf is not None
                else torch.zeros(output.gt_tokens.shape[0]),
            }
        )

    def _compute_ownership_mask(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        """Compute which samples this rank owns (first occurrence globally).

        In DDP with drop_last=False, samples may be duplicated across ranks.
        This method determines which samples this rank "owns" by finding
        the first global occurrence of each spec_idx.

        Parameters
        ----------
        local_spec_idx : torch.Tensor
            Spectrum indices for this rank's samples.

        Returns
        -------
        torch.Tensor
            Boolean mask indicating which local samples this rank owns.

        Notes
        -----
        A barrier is used before the ALLGATHER to synchronize all ranks. This is
        necessary because ranks may finish their validation batches at different
        times (e.g., due to different batch sizes from padding). Without this
        barrier, faster ranks would start the ALLGATHER while slower ranks are
        still processing, causing NCCL timeouts.
        """
        if self.trainer.world_size > 1:
            # Synchronize all ranks before the ALLGATHER to prevent timeout.
            # Ranks may finish validation at different times due to:
            # - Different batch sizes (last rank may have fewer samples from padding)
            # - GPU processing speed variations
            # Without this barrier, the ALLGATHER can timeout waiting for stragglers.
            dist.barrier()

            # Gather spec_idx from all ranks
            # Ensure local_spec_idx is on the correct device for all_gather
            local_spec_idx = local_spec_idx.to(self.device)
            all_spec_idx, sizes = all_gather_variable_tensor(
                local_spec_idx,
                self.trainer.world_size,
                self.device,
            )

            # Find first occurrence of each spec_idx in an *interleaved* global order.
            #
            # IMPORTANT: If we use the simple rank-concatenated order (rank0 then rank1
            # then rank2...), padding duplicates at the end of an epoch are almost
            # always "owned" by lower ranks. That creates severe load imbalance where
            # some ranks own 0 samples and race ahead into epoch-end collectives,
            # causing NCCL timeouts.
            #
            # Instead, we construct a global ordering that matches how batches are
            # effectively consumed across ranks: position 0 from rank0..rankN, then
            # position 1 from rank0..rankN, etc. This spreads ownership more evenly.
            world_size = self.trainer.world_size
            seen, interleaved_pos = self._build_interleaved_positions(
                all_spec_idx=all_spec_idx,
                sizes=sizes,
                world_size=world_size,
            )

            # Determine which local samples this rank owns.
            #
            # NOTE: `outputs_list` is stored on CPU (`detach().cpu()`), so downstream
            # indexing uses CPU tensors. Keep `owned_mask` on CPU to avoid
            # "indices should be either on cpu or on the same device" errors.
            rank = self.trainer.global_rank
            owned_mask = torch.zeros(len(local_spec_idx), dtype=torch.bool)
            for local_idx, spec_id in enumerate(local_spec_idx.tolist()):
                if seen[int(spec_id)] == interleaved_pos[rank][local_idx]:
                    owned_mask[local_idx] = True
        else:
            # Single GPU: deduplicate locally
            seen = set()
            owned_mask = torch.zeros(len(local_spec_idx), dtype=torch.bool)
            for i, spec_id in enumerate(local_spec_idx.tolist()):
                if spec_id not in seen:
                    seen.add(spec_id)
                    owned_mask[i] = True

        return owned_mask

    def _build_interleaved_positions(
        self, all_spec_idx: torch.Tensor, sizes: list[int], world_size: int
    ) -> tuple[dict[int, int], list[list[int]]]:
        """Create interleaved global positions and first-seen map."""
        per_rank: list[list[int]] = []
        offset = 0
        for sz in sizes:
            per_rank.append([int(x) for x in all_spec_idx[offset : offset + sz].tolist()])
            offset += sz

        max_len = max(sizes) if sizes else 0
        interleaved_pos: list[list[int]] = [[-1] * sz for sz in sizes]

        seen: dict[int, int] = {}
        global_pos = 0
        for i in range(max_len):
            for r in range(world_size):
                if i >= sizes[r]:
                    continue
                spec_id = per_rank[r][i]
                interleaved_pos[r][i] = global_pos
                if spec_id not in seen:
                    seen[spec_id] = global_pos
                global_pos += 1

        return seen, interleaved_pos

    def _concatenate_outputs(
        self, outputs_list: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate outputs from multiple batches, padding sequences to max length.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            List of output dictionaries from validation/test steps.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Tuple of (spec_idx, predictions, gt_tokens, prec_mz, prec_charge, conf).
        """
        local_spec_idx = torch.cat([o["spec_idx"] for o in outputs_list])

        # Find max sequence length across all batches for predictions and gt_tokens
        max_pred_len = max(o["prediction"].size(-1) for o in outputs_list)
        max_gt_len = max(o["gt_tokens"].size(-1) for o in outputs_list)

        # Pad predictions to max length before concatenating
        padded_predictions = []
        for o in outputs_list:
            pred = o["prediction"]
            if pred.size(-1) < max_pred_len:
                pad_size = max_pred_len - pred.size(-1)
                pred = functional.pad(pred, (0, pad_size), value=self.alphabet.padding_idx)
            padded_predictions.append(pred)
        local_predictions = torch.cat(padded_predictions)

        # Pad gt_tokens to max length before concatenating
        padded_gt_tokens = []
        for o in outputs_list:
            gt = o["gt_tokens"]
            if gt.size(-1) < max_gt_len:
                pad_size = max_gt_len - gt.size(-1)
                gt = functional.pad(gt, (0, pad_size), value=self.alphabet.padding_idx)
            padded_gt_tokens.append(gt)
        local_gt_tokens = torch.cat(padded_gt_tokens)

        local_prec_mz = torch.cat([o["prec_mz"] for o in outputs_list])
        local_prec_charge = torch.cat([o["prec_charge"] for o in outputs_list])
        local_conf = torch.cat([o["conf"] for o in outputs_list])

        return local_spec_idx, local_predictions, local_gt_tokens, local_prec_mz, local_prec_charge, local_conf

    def _log_metric_value(self, name: str, value: float | torch.Tensor | dict, prefix: str) -> None:
        """Log a metric value, handling different value types.

        Parameters
        ----------
        name : str
            Metric name.
        value : float | torch.Tensor | dict
            Metric value to log.
        prefix : str
            Metric name prefix ("val" or "test").
        """
        if isinstance(value, float) or (isinstance(value, torch.Tensor) and value.numel() == 1):
            self.log(  # type: ignore[attr-defined]
                name,
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                prog_bar=False,
            )
        elif isinstance(value, dict):
            prefixed_value = {f"{prefix}/{k}": v for k, v in value.items()}
            self.log_dict(  # type: ignore[attr-defined]
                prefixed_value,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                prog_bar=False,
            )
        else:
            msg = f"Unknown metric value type: {type(value)} for metric {name}"
            raise ValueError(msg)

    def _validate_metric_reductions(self, metric: torchmetrics.Metric, state_names: list[str]) -> None:
        """Validate that all metric states use sum reduction.

        Parameters
        ----------
        metric : torchmetrics.Metric
            The metric to validate.
        state_names : list[str]
            Names of the metric's state variables.

        Raises
        ------
        ValueError
            If any state uses a reduction function other than "sum".
        AttributeError
            If the metric does not have the expected _reductions attribute.
        """
        # TorchMetrics stores reduction functions in _reductions dict
        # This attribute is set by add_state() and should always exist
        if not isinstance(metric, torchmetrics.Metric):
            return
        reductions = metric._reductions
        for state_name in state_names:
            reduction_fx = reductions.get(state_name, "sum")
            # torchmetrics converts "sum" string to dim_zero_sum function
            # Check for both the string and function forms
            fx_name = str(getattr(reduction_fx, "__name__", "")) if callable(reduction_fx) else ""
            is_sum_reduction = (
                reduction_fx is None or reduction_fx == "sum" or (callable(reduction_fx) and "sum" in fx_name)
            )
            if not is_sum_reduction:
                raise ValueError(
                    f"Metric {type(metric).__name__} state '{state_name}' "
                    f"uses '{reduction_fx}' reduction, but manual sync only supports 'sum'. "
                    f"Either change the metric's dist_reduce_fx to 'sum' or use sync_on_compute=True (but might cause "
                    f"inaccurate results)."
                )

    def _sync_metric_states(self, metric: torch.nn.Module) -> None:
        """Manually sync all metric state tensors across ranks using ALLREDUCE.

        Why ``sync_on_compute=False``?
        -------------------------------
        We use manual synchronization instead of TorchMetrics' automatic sync
        (``sync_on_compute=True``) for several reasons:

        1. **Deduplication timing**: We need to deduplicate samples (remove
           padding duplicates) before metric updates, but after gathering
           across ranks. With automatic sync, TorchMetrics would sync during
           ``compute()`` before we can filter out duplicates.

        2. **Collective ordering**: TorchMetrics' automatic sync can cause
           NCCL hangs when some ranks skip ``update()`` calls (e.g., ranks
           with 0 owned samples after deduplication). Manual sync ensures all
           ranks participate in the same collectives.

        3. **Sum reduction only**: This manual sync assumes all metric states
           use ``dist_reduce_fx="sum"``. We validate this assumption below
           to catch any mismatched metrics early.

        Parameters
        ----------
        metric : torch.nn.Module
            A TorchMetrics metric with state tensors to sync.

        Raises
        ------
        ValueError
            If any metric state uses a reduction function other than "sum".
        """
        if self.trainer.world_size <= 1:
            return
        if not isinstance(metric, torchmetrics.Metric):
            return

        # Get all state keys from the metric (set by add_state)
        # TorchMetrics stores state names in _defaults dict
        if not hasattr(metric, "_defaults"):
            msg = f"Metric {type(metric).__name__} missing _defaults attribute"
            raise AttributeError(msg)
        state_names = list(metric._defaults.keys())

        self._validate_metric_reductions(metric, state_names)

        for state_name in state_names:
            if not hasattr(metric, state_name):
                msg = f"Metric {type(metric).__name__} missing state '{state_name}'"
                raise AttributeError(msg)
            state = metric.__getattribute__(state_name)
            if not isinstance(state, torch.Tensor):
                continue
            # Ensure tensor is on GPU for NCCL
            if not state.is_cuda:
                state = state.to(self.device)
                setattr(metric, state_name, state)
            # ALLREDUCE with SUM - aggregates across all ranks
            dist.all_reduce(state, op=dist.ReduceOp.SUM)

    def _sync_all_metrics(self, metrics: torch.nn.ModuleDict) -> None:
        """Synchronize all metric states across ranks.

        Parameters
        ----------
        metrics : torch.nn.ModuleDict
            The metrics to sync.

        Notes
        -----
        In multi-GPU settings, adds a barrier before ALLREDUCE operations to ensure
        all ranks have completed their metric updates before synchronization begins.
        """
        if self.trainer.world_size > 1 and dist.is_initialized():
            # Synchronize all ranks before the ALLREDUCE operations.
            # Phase 1 metric updates may take different times on different ranks
            # (depending on n_owned samples). Without this barrier, faster ranks
            # would start all_reduce while slower ranks are still updating metrics.
            dist.barrier()

        for metric in metrics.values():
            self._sync_metric_states(metric)

    def _process_epoch_end(
        self,
        outputs_list: list[dict[str, torch.Tensor]],
        metrics: torch.nn.ModuleDict,
        prefix: str,
    ) -> None:
        """Process epoch end: deduplicate and compute metrics.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            Stored outputs from validation/test steps.
        metrics : torch.nn.ModuleDict
            The metrics to update and compute.
        prefix : str
            Metric name prefix ("val" or "test").

        Notes
        -----
        IMPORTANT (DDP): All ranks must execute the same collective operations in the
        same order. The key collective here is ``_compute_ownership_mask()``, which
        calls ``all_gather_variable_tensor()`` and performs ALLGATHER operations.

        We avoid triggering Lightning's ``sync_dist`` reductions during logging here.
        Instead, metrics are synchronized inside ``metric.compute()`` (TorchMetrics),
        and we log without ``sync_dist`` to keep the collective order consistent.
        """
        has_local_outputs = bool(outputs_list)

        # Concatenate local outputs if we have any
        if has_local_outputs:
            local_spec_idx, local_predictions, local_gt_tokens, local_prec_mz, local_prec_charge, local_conf = (
                self._concatenate_outputs(outputs_list)
            )
        else:
            # Create empty tensor for ranks with no outputs - they still need to
            # participate in the ALLGATHER collective in _compute_ownership_mask()
            local_spec_idx = torch.empty(0, dtype=torch.long)
            local_predictions = None
            local_gt_tokens = None
            local_prec_mz = None
            local_prec_charge = None
            local_conf = None

        # CRITICAL (DDP): ALL ranks must call _compute_ownership_mask() to participate
        # in the ALLGATHER collectives. Ranks with empty outputs pass an empty tensor.
        owned_mask = self._compute_ownership_mask(local_spec_idx)

        n_owned = int(owned_mask.sum().item()) if len(owned_mask) > 0 else 0
        n_total = len(local_spec_idx)
        if n_owned < n_total and n_total > 0:
            logger.debug(
                f"Rank {self.trainer.global_rank}: Processing {n_owned}/{n_total} "
                f"{prefix} samples (rest are padding duplicates)"
            )

        # IMPORTANT (DDP): With manual aggregation, we:
        # 1. Each rank updates metrics with only its owned (deduplicated) samples
        # 2. Manually ALLREDUCE all metric state to get global aggregates
        # 3. All ranks compute the same global value
        # 4. Only rank 0 logs (to avoid duplicate logging)
        #
        # This ensures accurate global metrics while avoiding TorchMetrics' internal
        # sync which can hang when some ranks skip update().
        owned_any = n_owned > 0 and has_local_outputs
        if owned_any:
            # These assertions help the type checker understand that has_local_outputs=True
            # guarantees these variables are not None (they're set in the if-branch above)
            assert local_predictions is not None
            assert local_gt_tokens is not None
            assert local_prec_mz is not None
            assert local_prec_charge is not None
            assert local_conf is not None
            peptides_pred = local_predictions[owned_mask].to(self.device)
            peptide_truth = local_gt_tokens[owned_mask].to(self.device)
            prec_mz = local_prec_mz[owned_mask].to(self.device)
            prec_charge = local_prec_charge[owned_mask].to(self.device)
            conf = local_conf[owned_mask].to(self.device)

        # Phase 1: Update metrics with local owned samples
        for metric in metrics.values():
            if owned_any:
                metric.update(
                    peptides_pred,
                    peptide_truth,
                    prec_mz if metric.prec_mz_required else None,
                    prec_charge if metric.prec_charge_required else None,
                    conf if metric.conf_required else None,
                )

        # Phase 2: Sync all metric states across ranks (ALLREDUCE)
        # This must happen AFTER all updates and BEFORE any compute()
        # All ranks participate, ensuring consistent collective ordering
        self._sync_all_metrics(metrics)

        # Phase 3: Compute and log (all ranks compute same value, only rank 0 logs)
        is_main_rank = self.trainer.global_rank == 0
        for name, metric in metrics.items():
            value = metric.compute()
            if is_main_rank:
                self._log_metric_value(name, value, prefix)

        # Reset for next epoch
        for v in metrics.values():
            v.reset()
        outputs_list.clear()
