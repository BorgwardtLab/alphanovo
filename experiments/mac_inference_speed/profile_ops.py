"""List the operators that take the most host time during one batch's ``predict_step``.

On MPS, kernels run asynchronously, so an operator's host time is its dispatch cost unless it waits for the
device. Operators with large host time per call therefore mark either synchronisation points or per-step
Python overhead in the decoding loop.
"""

from pathlib import Path
from typing import Annotated

import torch
import typer
from hydra import compose, initialize_config_dir
from pyprojroot import here
from torch.profiler import ProfilerActivity, profile

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.runtime.controller import ModelController
from experiments.mac_inference_speed.bench import REFERENCE_DECODING, synchronize

app = typer.Typer(add_completion=False)


@app.command()
def main(
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to decode with.")],
    peak_path: Annotated[Path, typer.Option(help="Speclib HDF to take the batch from.")],
    rows: Annotated[int, typer.Option(help="Operators to list.")] = 30,
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Hydra overrides.")] = None,
) -> None:
    """Print the operators with the largest total host time in the second batch's ``predict_step``."""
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
    controller = ModelController(config)
    controller.prepare_inference()
    controller.initialize_data_module(test_paths=[peak_path])
    controller.datamodule.setup(stage="predict")
    loader = iter(controller.datamodule.predict_dataloader(include_labels=False))
    model = controller.model.to(device).eval()
    dtype = {"bf16-mixed": torch.bfloat16, "16-mixed": torch.float16}.get(str(config.training.precision))
    batches = [
        {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in next(loader).items()} for _ in range(2)
    ]
    with torch.inference_mode(), torch.autocast(accelerator, dtype=dtype or torch.float32, enabled=dtype is not None):
        model.predict_step(batches[0])
        synchronize(accelerator)
        with profile(activities=[ProfilerActivity.CPU]) as profiler:
            model.predict_step(batches[1])
            synchronize(accelerator)
    print(profiler.key_averages().table(sort_by="cpu_time_total", row_limit=rows, max_name_column_width=60))


if __name__ == "__main__":
    app()
