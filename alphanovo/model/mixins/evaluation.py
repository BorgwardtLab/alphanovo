"""Mixin for handling distributed evaluation with deduplication."""

import torch
import torch.distributed as dist
import torchmetrics
from loguru import logger

from alphanovo.model.distributed import all_gather_variable_tensor
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import DECODER_DIRECTIONS


class DistributedEvalMixin:
    """Mixin for handling distributed evaluation with deduplication.

    When using drop_last=False in DDP, some samples may be duplicated across
    ranks for padding. This mixin provides methods to:
    1. Store evaluation outputs during steps
    2. Determine sample ownership (first occurrence globally)
    3. Compute metrics only on owned samples to avoid double-counting
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._val_outputs: list[dict[str, torch.Tensor]] = []
        self._test_outputs: list[dict[str, torch.Tensor]] = []
        self._val_direction_outputs: dict[str, list[dict[str, torch.Tensor]]] = {
            direction: [] for direction in DECODER_DIRECTIONS
        }
        self._test_direction_outputs: dict[str, list[dict[str, torch.Tensor]]] = {
            direction: [] for direction in DECODER_DIRECTIONS
        }

    def _eval_batch_metadata(self, output: InferenceOutput) -> dict[str, torch.Tensor]:
        """Copy the per-batch metadata shared by all stored eval records to CPU.

        The directional and fused outputs of one batch carry the same
        spec_idx/gt_tokens/precursors/isolation_windows tensors, so this is
        materialized once per batch and reused across the stored records
        instead of paying the device-to-host copies three times.

        Parameters
        ----------
        output : InferenceOutput
            Any of the batch's inference outputs; only its shared metadata
            fields are read.

        Returns
        -------
        dict[str, torch.Tensor]
            CPU tensors for spec_idx, gt_tokens, prec_mz, prec_charge, and
            isolation_windows.
        """
        assert output.gt_tokens is not None, "gt_tokens required for validation/test outputs"
        assert output.precursors is not None, "precursors required for validation/test outputs"
        assert output.spec_idx is not None, "spec_idx required for validation/test outputs"
        n_spectra = output.gt_tokens.shape[0]
        return {
            "spec_idx": output.spec_idx.detach().cpu(),
            "gt_tokens": output.gt_tokens.detach().cpu(),
            "prec_mz": output.precursors[:, 2].detach().cpu(),
            "prec_charge": output.precursors[:, 1].detach().cpu(),
            "isolation_windows": output.isolation_windows.detach().cpu()
            if output.isolation_windows is not None
            else torch.full((n_spectra, 3), float("nan")),
        }

    def _store_eval_outputs(
        self,
        outputs_list: list[dict[str, torch.Tensor]],
        output: InferenceOutput,
        metadata: dict[str, torch.Tensor],
    ) -> None:
        """Store evaluation outputs for epoch-end deduplication.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            The list to append outputs to (_val_outputs or _test_outputs).
        output : InferenceOutput
            The inference output containing prediction and conf.
        metadata : dict[str, torch.Tensor]
            Shared per-batch CPU metadata from ``_eval_batch_metadata``,
            reused across the directional and fused records of one batch.
        """
        assert output.prediction is not None, "prediction required for validation/test outputs"
        output.discard_unknown_predictions(self.alphabet)
        prediction = output.prediction[:, 0] if output.prediction.dim() == 3 else output.prediction
        confidence = output.conf[:, 0] if output.conf is not None and output.conf.dim() == 2 else output.conf
        n_spectra = metadata["gt_tokens"].shape[0]
        outputs_list.append(
            {
                **metadata,
                "prediction": prediction.detach().cpu(),
                "conf": confidence.detach().cpu() if confidence is not None else torch.zeros(n_spectra),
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
        owned_mask = torch.ones(len(local_spec_idx), dtype=torch.bool)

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

            owned_mask = self._build_ownership_mask(
                all_spec_idx=all_spec_idx,
                sizes=sizes,
                world_size=self.trainer.world_size,
                rank=self.trainer.global_rank,
            )

        return owned_mask

    @staticmethod
    def _build_ownership_mask(
        all_spec_idx: torch.Tensor,
        sizes: list[int],
        world_size: int,
        rank: int,
    ) -> torch.Tensor:
        """Compute ownership mask via interleaved-order first-occurrence.

        Constructs a global ordering that interleaves positions across ranks
        (position 0 from rank 0..N, then position 1 from rank 0..N, etc.)
        and marks each sample as owned if it is the first occurrence of its
        ``spec_idx`` in that interleaved order. This spreads ownership evenly
        across ranks, avoiding load imbalance from rank-concatenated ordering.

        Parameters
        ----------
        all_spec_idx : torch.Tensor
            Concatenated spec indices from all ranks (from ALLGATHER).
        sizes : list[int]
            Number of samples per rank.
        world_size : int
            Number of ranks.
        rank : int
            The rank to compute the mask for.

        Returns
        -------
        torch.Tensor
            Boolean CPU mask of length ``sizes[rank]``.
        """
        max_len = max(sizes) if sizes else 0
        local_size = sizes[rank]
        if max_len == 0 or local_size == 0:
            return torch.ones(local_size, dtype=torch.bool)

        # Build (max_len, world_size) grid; -1 = padding for unequal sizes.
        padded = torch.full((max_len, world_size), -1, dtype=all_spec_idx.dtype)
        offset = 0
        for r, sz in enumerate(sizes):
            padded[:sz, r] = all_spec_idx[offset : offset + sz]
            offset += sz

        # Row-major flatten = interleaved order (pos0_r0, pos0_r1, ..., pos1_r0, ...)
        flat_spec = padded.reshape(-1)
        valid = flat_spec >= 0

        valid_indices = valid.nonzero(as_tuple=True)[0]
        valid_spec = flat_spec[valid_indices]
        valid_global_pos = torch.arange(len(valid_indices), dtype=torch.long)

        # First occurrence per spec_id via scatter-min.
        _, inverse = torch.unique(valid_spec, return_inverse=True)
        first_pos = torch.full((int(inverse.max().item()) + 1,), len(valid_indices), dtype=torch.long)
        first_pos.scatter_reduce_(0, inverse, valid_global_pos, reduce="amin")

        is_first = valid_global_pos == first_pos[inverse]

        # Map back to (max_len, world_size) grid and extract this rank's column.
        is_first_grid = torch.zeros(max_len * world_size, dtype=torch.bool)
        is_first_grid[valid_indices] = is_first

        return is_first_grid.reshape(max_len, world_size)[:local_size, rank]

    def _concatenate_outputs(
        self, outputs_list: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate outputs from multiple batches, padding sequences to max length.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            List of output dictionaries from validation/test steps.

        Returns
        -------
        tuple of torch.Tensor
            Tuple of (spec_idx, predictions, gt_tokens, prec_mz, prec_charge, conf,
            isolation_windows). ``isolation_windows`` has shape (N, 3) with NaN rows
            where a batch had no per-spectrum isolation window.
        """
        local_spec_idx = torch.cat([o["spec_idx"] for o in outputs_list])

        max_pred_len = max(o["prediction"].size(-1) for o in outputs_list)
        max_gt_len = max(o["gt_tokens"].size(-1) for o in outputs_list)
        local_predictions = torch.cat(
            [self.alphabet.pad_to_length(o["prediction"], max_pred_len) for o in outputs_list]
        )
        local_gt_tokens = torch.cat([self.alphabet.pad_to_length(o["gt_tokens"], max_gt_len) for o in outputs_list])

        local_prec_mz = torch.cat([o["prec_mz"] for o in outputs_list])
        local_prec_charge = torch.cat([o["prec_charge"] for o in outputs_list])
        local_conf = torch.cat([o["conf"] for o in outputs_list])
        local_isolation_windows = torch.cat([o["isolation_windows"] for o in outputs_list])

        return (
            local_spec_idx,
            local_predictions,
            local_gt_tokens,
            local_prec_mz,
            local_prec_charge,
            local_conf,
            local_isolation_windows,
        )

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
            self.log(
                name,
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                prog_bar=False,
            )
        elif isinstance(value, dict):
            prefixed_value = {f"{prefix}/{k}": v for k, v in value.items()}
            self.log_dict(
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

        ``_sync_metric_states`` synchronises metrics across ranks with a single
        ``dist.all_reduce(..., op=SUM)`` call. This is only correct when every
        state variable was registered with ``dist_reduce_fx="sum"``. If a
        metric used ``"cat"`` or ``"mean"`` instead, the sum would silently
        produce wrong values. This method is called before the all-reduce to
        catch the mismatch early.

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
            fx_name = str(reduction_fx.__name__) if callable(reduction_fx) else ""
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

        # The all_reduce below uses ReduceOp.SUM, so every metric state must
        # have been registered with dist_reduce_fx="sum". Validate before we
        # touch any state to fail fast on misconfigured metrics.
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
        Instead, metrics are synchronized by an explicit manual ALLREDUCE in
        ``_sync_all_metrics``/``_sync_metric_states`` (Phase 2) before ``metric.compute()``
        is called, and we log without ``sync_dist`` to keep the collective order consistent.
        """
        has_local_outputs = bool(outputs_list)

        # Concatenate local outputs if we have any
        if has_local_outputs:
            (
                local_spec_idx,
                local_predictions,
                local_gt_tokens,
                local_prec_mz,
                local_prec_charge,
                local_conf,
                local_isolation_windows,
            ) = self._concatenate_outputs(outputs_list)
        else:
            # Create empty tensor for ranks with no outputs - they still need to
            # participate in the ALLGATHER collective in _compute_ownership_mask()
            local_spec_idx = torch.empty(0, dtype=torch.long)
            local_predictions = None
            local_gt_tokens = None
            local_prec_mz = None
            local_prec_charge = None
            local_conf = None
            local_isolation_windows = None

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
            assert local_isolation_windows is not None
            peptides_pred = local_predictions[owned_mask].to(self.device)
            peptide_truth = local_gt_tokens[owned_mask].to(self.device)
            prec_mz = local_prec_mz[owned_mask].to(self.device)
            prec_charge = local_prec_charge[owned_mask].to(self.device)
            conf = local_conf[owned_mask].to(self.device)
            isolation_windows = local_isolation_windows[owned_mask].to(self.device)

        # Phase 1: Update metrics with local owned samples
        for metric in metrics.values():
            if owned_any:
                extra = {"isolation_windows": isolation_windows} if metric.isolation_windows_required else {}
                metric.update(
                    peptides_pred,
                    peptide_truth,
                    prec_mz if metric.prec_mz_required else None,
                    prec_charge if metric.prec_charge_required else None,
                    conf if metric.conf_required else None,
                    **extra,
                )

        # Phase 2: Sync all metric states across ranks (ALLREDUCE)
        # This must happen AFTER all updates and BEFORE any compute()
        # All ranks participate, ensuring consistent collective ordering
        self._sync_all_metrics(metrics)

        # Phase 3: Compute and log on all ranks (values are identical after
        # ALLREDUCE; loggers deduplicate via @rank_zero_only; callback_metrics
        # must be populated on every rank for ModelCheckpoint to work)
        for name, metric in metrics.items():
            value = metric.compute()
            self._log_metric_value(name, value, prefix)

        # Reset for next epoch
        for v in metrics.values():
            v.reset()
        outputs_list.clear()
