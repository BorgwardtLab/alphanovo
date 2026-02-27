"""Create a tiny AlphaNovo model checkpoint for functional testing.

This script creates a minimal AlphaNovo model, trains it on a few batches
of real data, and saves the checkpoint. The resulting checkpoint can be
used for functional testing without requiring large model weights.

Usage
-----
    python tests/create_tiny_alphanovo.py

The checkpoint will be saved to tests/test_data/tiny_alphanovo.ckpt
"""

import os
import sys

# Set environment variables before importing torch/lightning
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import lightning.pytorch as pl
import torch
from loguru import logger
from pyprojroot import here

# Add project root to path
sys.path.insert(0, str(here()))

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.tokenizers import Alphabet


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
        Model dimension (default: 32).
    n_head : int
        Number of attention heads (default: 2).
    n_layers : int
        Number of transformer layers (default: 1).
    dim_feedforward : int
        Feedforward dimension (default: 64).
    max_length : int
        Maximum sequence length (default: 50).
    n_beams : int
        Number of beams for beam search (default: 1).
    num_return_sequences : int
        Number of sequences to return (default: 1).

    Returns
    -------
    AlphaNovo
        A tiny AlphaNovo model instance.

    Notes
    -----
    Uses settings that match the production checkpoint structure:
    - `cosine_schedule_period_iters` instead of `schedule_type`
    - `norm_first=False` and `activation="relu"` to match production defaults
    """
    alphabet = Alphabet()
    return AlphaNovo(
        alphabet=alphabet,
        dim_model=dim_model,
        n_head=n_head,
        n_layers=n_layers,
        dim_feedforward=dim_feedforward,
        max_length=max_length,
        n_beams=n_beams,
        num_return_sequences=num_return_sequences,
        dropout=0.0,
        lr=5e-4,
        warmup_iters=1,  # Minimal warmup for 5-step training
        # Match production checkpoint settings
        norm_first=False,
        activation="relu",
        max_charge=10,
        context_config=ContextConfig(enabled=False),
    )


def create_dataloader(
    data_path: str,
    alphabet: Alphabet,
    batch_size: int = 4,
    n_peaks: int = 100,
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for training.

    Parameters
    ----------
    data_path : str
        Path to the HDF5 dataset.
    alphabet : Alphabet
        Alphabet for tokenization.
    batch_size : int
        Batch size (default: 4).
    n_peaks : int
        Maximum number of peaks per spectrum (default: 100).

    Returns
    -------
    DataLoader
        PyTorch DataLoader for training.
    """
    dataset = InMemoryDataset(
        data_path,
        preprocessing=PreprocessingConfig(n_peaks=n_peaks),
        is_preprocessed=False,
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=Collator(alphabet),
        num_workers=0,
    )


def train_tiny_model(
    model: AlphaNovo,
    train_loader: torch.utils.data.DataLoader,
    n_batches: int = 5,
    device: str = "auto",
) -> pl.Trainer:
    """Train the model on a few batches.

    Parameters
    ----------
    model : AlphaNovo
        The model to train.
    train_loader : DataLoader
        Training data loader.
    n_batches : int
        Number of batches to train on (default: 5).
    device : str
        Device to use ("auto", "cpu", "cuda", etc.).

    Returns
    -------
    pl.Trainer
        The trainer instance.
    """

    # Create a simple datamodule wrapper
    class SimpleDataModule(pl.LightningDataModule):
        def __init__(self, train_dl):
            super().__init__()
            self._train_dl = train_dl

        def train_dataloader(self):
            return self._train_dl

    datamodule = SimpleDataModule(train_loader)

    # Configure trainer for minimal training
    trainer = pl.Trainer(
        accelerator=device,
        devices=1,
        max_steps=n_batches,
        enable_checkpointing=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        logger=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        precision="16-mixed",  # Match production checkpoint (MixedPrecision)
    )

    # Train
    logger.info(f"Training on {n_batches} batches...")
    trainer.fit(model, datamodule=datamodule)

    return trainer


def save_checkpoint_with_structure(
    model: AlphaNovo,
    trainer: pl.Trainer,
    checkpoint_path: str,
) -> None:
    """Save checkpoint with the same structure as production checkpoints.

    This adds the `_orig_mod.` prefix to state dict keys and includes all
    the standard Lightning checkpoint fields.

    Parameters
    ----------
    model : AlphaNovo
        The trained model.
    trainer : pl.Trainer
        The trainer instance.
    checkpoint_path : str
        Path to save the checkpoint.
    """
    # Get original state dict
    original_state_dict = model.state_dict()

    # Add _orig_mod. prefix only at top level (to match torch.compile format)
    # Production checkpoints have: encoder._orig_mod.xxx and decoder._orig_mod.xxx
    prefixed_state_dict = {}
    for key, value in original_state_dict.items():
        if key.startswith("encoder."):
            # Only add prefix after "encoder.", not to nested modules
            new_key = "encoder._orig_mod." + key[len("encoder.") :]
            prefixed_state_dict[new_key] = value
        elif key.startswith("decoder."):
            # Only add prefix after "decoder.", not to nested modules
            new_key = "decoder._orig_mod." + key[len("decoder.") :]
            prefixed_state_dict[new_key] = value
        else:
            prefixed_state_dict[key] = value

    # Build full checkpoint structure matching production
    checkpoint = {
        # Core model data
        "state_dict": prefixed_state_dict,
        "hyper_parameters": dict(model.hparams),
        "hparams_name": "kwargs",
        # Lightning version
        "pytorch-lightning_version": pl.__version__,
        # Training state
        "epoch": trainer.current_epoch,
        "global_step": trainer.global_step,
        # Optimizer and scheduler state
        "optimizer_states": [opt.state_dict() for opt in trainer.optimizers],
        "lr_schedulers": [config.scheduler.state_dict() for config in trainer.lr_scheduler_configs],
        # Callbacks state
        "callbacks": {},
        # Training loops state
        "loops": {
            "fit_loop": trainer.fit_loop.state_dict(),
        },
        # Mixed precision state
        "MixedPrecision": {"scaler": trainer.scaler.state_dict()}
        if hasattr(trainer, "scaler") and trainer.scaler is not None
        else {},
    }

    torch.save(checkpoint, checkpoint_path)


def main():
    """Create and save a tiny AlphaNovo checkpoint."""
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",
    )

    # Paths
    data_dir = here() / "tests" / "test_data"
    train_data_path = data_dir / "Homo_sapiens.hdf"
    checkpoint_path = data_dir / "tiny_alphanovo.ckpt"

    # Check data exists
    if not train_data_path.exists():
        logger.error(f"Training data not found: {train_data_path}")
        sys.exit(1)

    logger.info("Creating tiny AlphaNovo model...")
    model = create_tiny_alphanovo()

    # Log model size
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    logger.info(f"Loading training data from {train_data_path}")
    train_loader = create_dataloader(
        str(train_data_path),
        model.alphabet,
        batch_size=4,
        n_peaks=100,
    )
    logger.info(f"Dataset size: {len(train_loader.dataset)} samples")

    # Train on 5 batches
    logger.info("Starting training...")
    trainer = train_tiny_model(
        model,
        train_loader,
        n_batches=5,
        device="auto",
    )

    # Save checkpoint with production-equivalent structure
    logger.info(f"Saving checkpoint to {checkpoint_path}")
    save_checkpoint_with_structure(model, trainer, str(checkpoint_path))

    # Verify checkpoint structure
    logger.info("Verifying checkpoint structure...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    logger.info(f"Checkpoint keys: {sorted(ckpt.keys())}")
    logger.info(f"State dict keys count: {len(ckpt['state_dict'])}")

    # Check for _orig_mod. prefix
    sample_key = next(iter(ckpt["state_dict"].keys()))
    if "_orig_mod." in sample_key:
        logger.success("State dict keys have _orig_mod. prefix (matches production)")
    else:
        logger.warning(f"State dict keys don't have _orig_mod. prefix: {sample_key}")

    logger.success(f"Checkpoint saved: {checkpoint_path}")
    logger.info(f"Checkpoint size: {checkpoint_path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
