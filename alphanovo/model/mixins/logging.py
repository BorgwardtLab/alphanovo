"""Training metric and step counter logging."""

import torch
import torch.distributed as dist
from lightning.pytorch import Trainer


class TrainingStepLoggingMixin:
    """Mixin class providing custom step counter logging for training.

    This mixin provides methods to log custom step counters that enable
    consistent comparison across different training configurations (e.g.,
    gradient accumulation vs. multi-GPU gradient summing).

    The logged metrics can be used as custom X-axes in W&B/TensorBoard:
    - backward_step: Increments every backward pass (useful for comparing
      runs with different accumulate_grad_batches settings)
    - optimizer_step: The global optimizer step count
    - samples_seen: Total number of samples processed

    This class assumes the inheriting class has the following attributes:
    - trainer: PyTorch Lightning Trainer instance
    - log_dict: PyTorch Lightning's log_dict method

    Why not a callback?
    -------------------
    This logic is implemented as a mixin rather than a Lightning Callback because
    it requires access to the effective ``batch_size`` of the current step to
    compute ``samples_seen``. While callbacks have access to the raw ``batch``
    object, extracting the batch size requires knowledge of the specific data
    structure (e.g., ``BatchDict``, tuple, or custom object), which couples the
    callback to the data implementation. By keeping this in the model's
    ``training_step``, we can pass the known batch size directly.

    Example
    -------
    In W&B, change the X-axis from "Step" to "backward_step" to compare
    runs with different gradient accumulation settings on the same scale.
    """

    @torch.no_grad()
    def _log_training_metrics(self, metrics: dict[str, torch.Tensor | None]) -> None:
        """Log step means over the ranks that produced each metric, using one collective."""
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            zero = torch.zeros((), device=self.device, dtype=torch.float32)
            one = torch.ones_like(zero)
            present = [value is not None for value in metrics.values()]
            values = [zero if value is None else value.reshape(()) for value in metrics.values()]
            counts = [one if included else zero for included in present]
            packed = torch.stack(values + counts).view(2, -1)
            dist.all_reduce(packed)
            sums, contributing = packed.unbind()
            means = sums / contributing.clamp_min(1)
            # A locally present metric is present globally. Read counts only if a local value is missing.
            if not all(present):
                present = contributing.tolist()
            metrics = {
                name: value for name, value, included in zip(metrics, means.unbind(), present, strict=True) if included
            }

        for name, value in metrics.items():
            if value is not None:
                self.log(
                    f"train/{name}",
                    value.detach(),
                    on_step=True,
                    on_epoch=False,
                    prog_bar=name == "train_teacher_forcing_loss",
                )

    def _log_step_counters(self, batch_size: int) -> None:
        """Log custom step counters for training comparison.

        This method logs three metrics that can be used as X-axes in
        logging dashboards to compare runs with different training
        configurations.

        Parameters
        ----------
        batch_size : int
            The batch size of the current training step (per GPU).

        Notes
        -----
        - forward_step: Total number of forward passes (same as total_batch_idx).
        - backward_step: Total number of backward passes. In gradient accumulation,
          each forward pass has one backward pass, so backward_step equals forward_step.
          This is useful for comparing runs with different accumulate_grad_batches.
        - optimizer_step: The global optimizer step (increments after
          accumulate_grad_batches backward passes).
        - samples_seen: Total samples processed = forward_step * batch_size * world_size.
          This accounts for all GPUs processing data in parallel.
        """
        trainer: Trainer = self.trainer

        forward_step = trainer.fit_loop.total_batch_idx
        backward_step = forward_step  # One backward pass per forward pass
        optimizer_step = trainer.global_step
        world_size = trainer.world_size
        samples_seen = forward_step * batch_size * world_size

        self.log_dict(
            {
                "train/forward_step": float(forward_step),
                "train/backward_step": float(backward_step),
                "train/optimizer_step": float(optimizer_step),
                "train/samples_seen": float(samples_seen),
                "train/batch_size": float(batch_size),
                "train/world_size": float(world_size),
            },
            on_step=True,
            on_epoch=False,
        )
