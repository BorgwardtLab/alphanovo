"""Dataset validation script for alphanovo.

This script validates that a dataset can be properly loaded and processed through the alphanovo pipeline.
It performs the following checks:
1. Verifies the dataset path exists
2. Attempts to load the dataset using InMemoryDataset
3. Processes batches through a DataLoader to ensure data can be properly collated
4. Reports statistics about the processed data

Usage:
    typer scripts/preprocessing/validate_dataset.py run DATASET_PATH [OPTIONS]

Example:
    typer scripts/preprocessing/validate_dataset.py run \
        /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/training/ \
        --num-workers 100 --min-sequence-coverage 0.8 --n-peaks 800 --pin-memory

Get help:
    typer scripts/preprocessing/validate_dataset.py run --help
"""

import sys
from pathlib import Path

import torch
import typer
from loguru import logger
from tqdm import tqdm

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.tokenizers import Alphabet

app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913 # Too many arguments
    dataset_path: str = typer.Argument(..., help="Path to the dataset to validate"),
    min_sequence_coverage: float = typer.Option(0.0, help="Minimum sequence coverage to filter by"),
    n_peaks: int = typer.Option(150, help="Number of peaks to use"),
    batch_size: int = typer.Option(2048, help="Batch size for validation"),
    num_workers: int = typer.Option(18, help="Number of workers for data loading"),
    max_batches: int | None = typer.Option(None, help="Maximum number of batches to process (None for all)"),
    pin_memory: bool = typer.Option(default=True, help="Use pin memory for data loading"),  # noqa: FBT001
) -> None:
    """Validate that a dataset can be loaded and processed correctly.

    Args:
        dataset_path: Path to the dataset directory containing the data files
        min_sequence_coverage: Minimum sequence coverage threshold for filtering samples
        n_peaks: Number of peaks to consider for each spectrum
        batch_size: Number of samples to process in each batch
        num_workers: Number of worker processes for data loading
        max_batches: Maximum number of batches to process (None for all batches)

    Returns
    -------
        None. Exits with status code 1 if validation fails, 0 if successful.

    Raises
    ------
        Exception: If there are any errors during dataset loading or processing
    """
    logger.info(f"Validating dataset at: {dataset_path}")
    logger.info(
        f"Parameters: coverage={min_sequence_coverage}, n_peaks={n_peaks}, "
        f"batch_size={batch_size}, num_workers={num_workers}, "
        f"max_batches={max_batches if max_batches is not None else 'all'}"
    )

    # Check if dataset path exists
    if not Path(dataset_path).exists():
        logger.error(f"Dataset path does not exist: {dataset_path}")
        sys.exit(1)

    try:
        # Create dataset
        dataset = InMemoryDataset(
            dataset_path,
            min_sequence_coverage=min_sequence_coverage,
            preprocessing=PreprocessingConfig(n_peaks=n_peaks),
        )

        logger.info(f"Dataset loaded successfully with {len(dataset)} samples")

        if len(dataset) == 0:
            logger.warning("Dataset is empty!")
            sys.exit(1)

        # Create alphabet and collator
        alphabet = Alphabet()
        collator = Collator(alphabet)

        # Create dataloader
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        # Process batches
        total_samples = 0
        batch_count = 0

        for batch in tqdm(dataloader, desc="Validating dataset"):
            spectra = batch["spectra"]
            current_batch_size = spectra.shape[0]
            total_samples += current_batch_size
            batch_count += 1

        logger.success(f"Dataset validation complete! Processed {total_samples} samples in {batch_count} batches")

    except Exception as e:
        logger.error(f"Error validating dataset: {e!s}")
        raise


if __name__ == "__main__":
    app()
