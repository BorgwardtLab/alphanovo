"""Throughput benchmark callback for scaling studies."""

import time
from typing import Any

import lightning.pytorch as pl
from lightning import LightningModule, Trainer
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger


class ThroughputBenchmark(pl.Callback):
    """Measure steady-state training throughput for scaling studies.

    The callback skips the first ``warmup_steps`` optimizer updates, then
    wall-clocks the next ``measure_steps`` updates and emits a single
    ``BENCHMARK_RESULT`` line via loguru on global rank 0. It then tells
    the trainer to stop, so the job ends as soon as the window completes.

    Parameters
    ----------
    warmup_steps : int
        Number of optimizer updates to skip before timing starts.
    measure_steps : int
        Number of optimizer updates to include in the throughput window.
    global_batch_size : int
        Effective global batch size per optimizer step, i.e.
        ``per_gpu_batch_size * world_size * accumulate_grad_batches``.
        Used to convert wall time to samples/second.
    """

    def __init__(
        self,
        *,
        warmup_steps: int,
        measure_steps: int,
        global_batch_size: int,
    ) -> None:
        super().__init__()
        self.warmup_steps = warmup_steps
        self.measure_steps = measure_steps
        self.global_batch_size = global_batch_size
        self._start_time: float | None = None
        self._done: bool = False

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self._done:
            return

        step = trainer.global_step

        if self._start_time is None and step >= self.warmup_steps:
            self._start_time = time.perf_counter()
            if trainer.is_global_zero:
                logger.info(
                    f"BENCHMARK_WARMUP_DONE step={step} "
                    f"world_size={trainer.world_size} "
                    f"global_batch_size={self.global_batch_size}"
                )
            return

        if self._start_time is not None and step >= self.warmup_steps + self.measure_steps:
            elapsed = time.perf_counter() - self._start_time
            samples = self.measure_steps * self.global_batch_size
            sps = samples / elapsed
            sec_per_step = elapsed / self.measure_steps

            if trainer.is_global_zero:
                logger.info(
                    "BENCHMARK_RESULT "
                    f"warmup_steps={self.warmup_steps} "
                    f"measure_steps={self.measure_steps} "
                    f"global_batch_size={self.global_batch_size} "
                    f"world_size={trainer.world_size} "
                    f"elapsed_sec={elapsed:.4f} "
                    f"samples_per_sec={sps:.2f} "
                    f"sec_per_step={sec_per_step:.4f}"
                )
            self._done = True
            trainer.should_stop = True
