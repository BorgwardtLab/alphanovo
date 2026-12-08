"""Split the time of ``AlphaNovo.predict_step`` into its stages on one device.

Loads the checkpoint, takes the first batches of an input and runs ``predict_step`` under the precision's
autocast, with the encoder, each directional generation, the candidate re-scoring and the confidence head
wrapped in synchronised timers. The stage shares show where decoding spends its time on a device.
"""

import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import torch
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.cache import DecoderCache
from alphanovo.model.datamodule import PREDICTION_GROUP_BATCHES
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.runtime.controller import ModelController
from experiments.mac_inference_speed.bench import REFERENCE_DECODING, synchronize, use_prediction_order

app = typer.Typer(add_completion=False)


def wrap(owner: object, name: str, label: str, accelerator: str, totals: dict[str, float]) -> None:
    """Replace ``owner.name`` by a version that adds its synchronised seconds to ``totals[label]``."""
    original: Callable[..., Any] = getattr(owner, name)

    def timed(*args: Any, **kwargs: Any) -> Any:
        synchronize(accelerator)
        tic = time.perf_counter()
        result = original(*args, **kwargs)
        synchronize(accelerator)
        totals[label] += time.perf_counter() - tic
        return result

    setattr(owner, name, timed)


def instrument(model: torch.nn.Module, accelerator: str) -> tuple[dict[str, float], dict[str, int]]:
    """Wrap the stages of ``predict_step`` in synchronised timers and count cached decoder steps."""
    totals: dict[str, float] = defaultdict(float)
    wrap(model, "_encode_batch", "encoder", accelerator, totals)
    wrap(model, "_constrained_generation", "beam generation (both directions)", accelerator, totals)
    wrap(model, "_autoregressive_greedy_decode", "greedy generation (both directions)", accelerator, totals)
    wrap(PeptideDecoder, "forward_candidates", "candidate re-scoring", accelerator, totals)
    wrap(PeptideDecoder, "_step_cached", "  decoder steps", accelerator, totals)
    wrap(PeptideDecoder, "_cache_encoder", "  cross-attention cache", accelerator, totals)
    for name in (
        "_get_top_k_continuations",
        "_get_running_beams_for_next_iteration",
        "_update_finished_beams",
        "_update_model_kwargs_for_generation",
        "prepare_inputs_for_generation",
        "_check_early_stop_heuristic",
        "_beam_search_has_unfinished_sequences",
        "compute_transition_scores",
    ):
        wrap(model, name, f"  hf {name}", accelerator, totals)
    wrap(DecoderCache, "reorder_cache", "  hf reorder_cache", accelerator, totals)
    wrap(PeptideDecoder, "forward", "  decoder forward (prefill and steps)", accelerator, totals)
    steps = {"count": 0}
    original_step = PeptideDecoder._step_cached

    def counted(self: PeptideDecoder, *args: Any, **kwargs: Any) -> torch.Tensor:
        steps["count"] += 1
        return original_step(self, *args, **kwargs)

    PeptideDecoder._step_cached = counted
    if model.confidence_head is not None:
        wrap(model.confidence_head, "confidence", "confidence head", accelerator, totals)
    return totals, steps


@app.command()
def main(  # noqa: PLR0913
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to decode with.")],
    peak_path: Annotated[Path, typer.Option(help="Speclib HDF to take the batches from.")],
    batches: Annotated[
        int | None, typer.Option(help="Timed batches after one warm-up batch; all when omitted.")
    ] = None,
    order: Annotated[
        str, typer.Option(help="Prediction order: mass_peaks (the repository's), mass or peaks.")
    ] = "mass_peaks",
    group_batches: Annotated[
        int, typer.Option(help="Batches per mass group for mass_peaks.")
    ] = PREDICTION_GROUP_BATCHES,
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Hydra overrides.")] = None,
) -> None:
    """Log the seconds of each stage of ``predict_step`` summed over ``batches`` batches."""
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        config = compose(
            config_name="inference",
            overrides=[
                f"inference.model.checkpoint={checkpoint}",
                f"inference.peak_path={peak_path}",
                "inference.output_path=/tmp/unused",
                "inference.compute_metrics=false",
                *REFERENCE_DECODING,
                *(overrides or []),
            ],
        )
    accelerator = str(config.compute.accelerator)
    device = torch.device(accelerator)
    use_prediction_order(order, group_batches)
    controller = ModelController(config)
    controller.prepare_inference()
    controller.initialize_data_module(test_paths=[peak_path])
    controller.datamodule.setup(stage="predict")
    loader = controller.datamodule.predict_dataloader(include_labels=False)
    model = controller.model.to(device).eval()
    dtype = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(str(config.training.precision))

    totals, steps = instrument(model, accelerator)

    spectra = 0
    peaks_real = peaks_padded = 0
    for index, raw in enumerate(loader):
        if batches is not None and index > batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
        if index == 1:
            totals.clear()
            spectra = 0
            steps["count"] = 0
        synchronize(accelerator)
        tic = time.perf_counter()
        with (
            torch.inference_mode(),
            torch.autocast(accelerator, dtype=dtype or torch.float32, enabled=dtype is not None),
        ):
            model.predict_step(batch)
        synchronize(accelerator)
        totals["predict_step"] += time.perf_counter() - tic
        spectra += batch["spectra"].size(0)
        if index > 0:
            peak_rows = batch["spectra"][..., 0] > 0
            peaks_real += int(peak_rows.sum())
            peaks_padded += peak_rows.numel()

    stages = " | ".join(f"{name} {seconds:.2f}s" for name, seconds in totals.items() if name != "predict_step")
    logger.info(
        "torch {} {} {} batch={} beams={} order={} | {} spectra in {:.2f}s = {:.1f} spectra/s | decoder steps {} | "
        "peak padding {:.0%} | {}",
        torch.__version__,
        accelerator,
        config.training.precision,
        config.loaders.val_batch_size,
        config.model.n_beams,
        order,
        spectra,
        totals["predict_step"],
        spectra / totals["predict_step"],
        steps["count"],
        1 - peaks_real / peaks_padded,
        stages,
    )


if __name__ == "__main__":
    app()
