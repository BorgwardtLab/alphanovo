"""Create the tiny AlphaNovo checkpoint used by functional tests.

Usage
-----
Run from the repository root::

    uv run python tests/test_data/create_tiny_alphanovo.py
"""

from pathlib import Path
from typing import Annotated

import lightning.pytorch as pl
import torch
import typer
from loguru import logger
from pyprojroot import here

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.tokenizers import Alphabet

app = typer.Typer(add_completion=False)
TEST_DATA_DIR = here() / "tests" / "test_data"


class _SingleLoaderDataModule(pl.LightningDataModule):
    """Minimal data module exposing one training loader."""

    def __init__(self, train_loader: torch.utils.data.DataLoader) -> None:
        super().__init__()
        self._train_loader = train_loader

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Return the fixture-training loader."""
        return self._train_loader


def create_tiny_alphanovo(
    dim_model: int = 32,
    n_head: int = 2,
    n_layers: int = 1,
    dim_feedforward: int = 64,
    max_length: int = 50,
    n_beams: int = 1,
    num_return_sequences: int = 1,
) -> AlphaNovo:
    """Create a tiny AlphaNovo model for testing.

    Parameters
    ----------
    dim_model : int
        Model dimension.
    n_head : int
        Number of attention heads.
    n_layers : int
        Number of encoder and decoder layers.
    dim_feedforward : int
        Feedforward dimension.
    max_length : int
        Maximum sequence length.
    n_beams : int
        Number of beams for beam search.
    num_return_sequences : int
        Number of sequences to return.

    Returns
    -------
    AlphaNovo
        Tiny model matching ``config/model/test.yaml``.
    """
    return AlphaNovo(
        alphabet=Alphabet(),
        dim_model=dim_model,
        n_head=n_head,
        n_layers=n_layers,
        dim_feedforward=dim_feedforward,
        max_length=max_length,
        n_beams=n_beams,
        num_return_sequences=num_return_sequences,
        dropout=0.0,
        warmup_iters=1,
        activation="relu",
        max_charge=10,
        context_config=ContextConfig(enabled=False),
    )


def create_dataloader(
    data_path: Path,
    alphabet: Alphabet,
    *,
    seed: int,
    batch_size: int = 4,
    n_peaks: int = 100,
) -> torch.utils.data.DataLoader:
    """Create the deterministic fixture-training loader.

    Parameters
    ----------
    data_path : Path
        HDF5 test dataset.
    alphabet : Alphabet
        Peptide alphabet.
    seed : int
        Shuffle seed.
    batch_size : int
        Training batch size.
    n_peaks : int
        Maximum peaks per spectrum.

    Returns
    -------
    torch.utils.data.DataLoader
        Seeded training loader.
    """
    dataset = InMemoryDataset(
        str(data_path),
        preprocessing=PreprocessingConfig(n_peaks=n_peaks),
        is_preprocessed=False,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=Collator(alphabet),
        num_workers=0,
        generator=generator,
    )


def train_tiny_model(
    model: AlphaNovo,
    train_loader: torch.utils.data.DataLoader,
    *,
    n_batches: int,
    accelerator: str,
    precision: str,
) -> pl.Trainer:
    """Train the fixture model for a small fixed number of batches.

    Parameters
    ----------
    model : AlphaNovo
        Model to train.
    train_loader : torch.utils.data.DataLoader
        Training loader.
    n_batches : int
        Number of optimizer steps.
    accelerator : str
        Lightning accelerator name.
    precision : str
        Lightning precision setting.

    Returns
    -------
    pl.Trainer
        Completed trainer containing optimizer and loop state.
    """
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_steps=n_batches,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        precision=precision,
        deterministic=True,
    )
    logger.info(f"Training on {n_batches} batches")
    trainer.fit(model, datamodule=_SingleLoaderDataModule(train_loader))
    return trainer


def save_checkpoint_with_structure(
    model: AlphaNovo,
    trainer: pl.Trainer,
    checkpoint_path: Path,
) -> None:
    """Save a Lightning-compatible checkpoint with compiled-key prefixes.

    Parameters
    ----------
    model : AlphaNovo
        Trained model.
    trainer : pl.Trainer
        Trainer containing optimizer and loop state.
    checkpoint_path : Path
        Destination checkpoint path.
    """
    state_dict = {}
    for key, value in model.state_dict().items():
        if key.startswith("encoder."):
            checkpoint_key = "encoder._orig_mod." + key.removeprefix("encoder.")
        elif key.startswith("decoders."):
            module, direction, parameter = key.split(".", 2)
            checkpoint_key = f"{module}.{direction}._orig_mod.{parameter}"
        else:
            checkpoint_key = key
        state_dict[checkpoint_key] = value

    checkpoint = {
        "state_dict": state_dict,
        "hyper_parameters": dict(model.hparams),
        "hparams_name": "kwargs",
        "pytorch-lightning_version": pl.__version__,
        "epoch": trainer.current_epoch,
        "global_step": trainer.global_step,
        "optimizer_states": [optimizer.state_dict() for optimizer in trainer.optimizers],
        "lr_schedulers": [config.scheduler.state_dict() for config in trainer.lr_scheduler_configs],
        "callbacks": {},
        "loops": {"fit_loop": trainer.fit_loop.state_dict()},
        "MixedPrecision": (
            {"scaler": trainer.scaler.state_dict()} if hasattr(trainer, "scaler") and trainer.scaler is not None else {}
        ),
    }
    model.on_save_checkpoint(checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)


@app.command()
def main(
    data_path: Annotated[Path, typer.Option(help="HDF5 fixture used for the five training steps.")] = (
        TEST_DATA_DIR / "Homo_sapiens.hdf"
    ),
    output: Annotated[Path, typer.Option(help="Destination checkpoint.")] = TEST_DATA_DIR / "tiny_alphanovo.ckpt",
    seed: Annotated[int, typer.Option(min=0, help="Model and dataloader seed.")] = 42,
    n_batches: Annotated[int, typer.Option(min=1, help="Number of optimizer steps.")] = 5,
    accelerator: Annotated[str, typer.Option(help="Lightning accelerator.")] = "cpu",
    precision: Annotated[str, typer.Option(help="Lightning precision setting.")] = "32-true",
) -> None:
    """Regenerate the committed tiny AlphaNovo checkpoint."""
    pl.seed_everything(seed, workers=True)
    model = create_tiny_alphanovo()
    logger.info(f"Model parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    train_loader = create_dataloader(data_path, model.alphabet, seed=seed)
    logger.info(f"Dataset size: {len(train_loader.dataset)} samples")
    trainer = train_tiny_model(
        model,
        train_loader,
        n_batches=n_batches,
        accelerator=accelerator,
        precision=precision,
    )
    save_checkpoint_with_structure(model, trainer, output)

    checkpoint = torch.load(output, map_location="cpu", weights_only=False)
    output_weight = checkpoint["state_dict"]["decoders.n_to_c._orig_mod.final.weight"]
    if output_weight.shape[0] != model.alphabet.vocab_size:
        raise RuntimeError(
            f"Checkpoint output vocabulary is {output_weight.shape[0]}, expected {model.alphabet.vocab_size}."
        )
    logger.success(f"Saved {output} ({output.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    app()
