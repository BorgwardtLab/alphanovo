import gc
import os
import time
from typing import Any

import hydra
import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch
from loguru import logger
from pyprojroot import here
from torch.utils.data import DataLoader
from tqdm import tqdm

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import (
    SpectraDataset,
    SpectraIterableDataset,
    UniformSpectraDataset,
)
from alphanovo.tokenizers import Alphabet


def cleanup_memory() -> None:
    """Force cleanup of memory between dataset runs."""
    # Delete any CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Force garbage collection
    gc.collect()

    # Sleep briefly to allow OS to reclaim memory
    time.sleep(1)


def get_current_memory() -> float:
    """Get current memory usage in MB, including child processes."""
    process = psutil.Process()
    mem_info = process.memory_info()
    total_mem = mem_info.rss
    for child in process.children(recursive=True):
        try:
            child_mem = child.memory_info().rss
            total_mem += child_mem
        except psutil.NoSuchProcess:
            pass
    return total_mem / (1024**2)


def plot_benchmark_results(df: pd.DataFrame) -> None:
    """Plot benchmark results for different datasets.

    Creates a figure with three subplots showing:
    1. Batch processing time vs batch size for each dataset
    2. Dataset initialization time comparison
    3. Dataset memory usage comparison

    Args:
        df (pd.DataFrame): DataFrame containing benchmark results with columns:
            - Dataset: Name of the dataset
            - Batch Size: Size of each batch
            - Average Batch Time (s): Average time to process a batch
            - Dataset Init Time (s): Time to initialize the dataset
            - Dataset Init Memory (MB): Memory used to initialize the dataset
    """
    # Previous plotting code remains the same
    unique_datasets = df["Dataset"].unique()
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = dict(zip(unique_datasets, default_colors[: len(unique_datasets)], strict=False))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

    for dataset in unique_datasets:
        dataset_data = df[df["Dataset"] == dataset]
        label = dataset.replace("Dataset", "")
        ax1.plot(
            dataset_data["Batch Size"],
            dataset_data["Average Batch Time (s)"],
            marker="o",
            label=label,
            color=color_map[dataset],
        )

    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Average Batch Time (s)")
    ax1.set_title("Batch Processing Time vs Batch Size")
    ax1.grid(visible=True)
    ax1.legend()

    init_times = df.groupby("Dataset")["Dataset Init Time (s)"].first()
    labels = [x.replace("Dataset", "") for x in init_times.index]
    colors = [color_map[x] for x in init_times.index]
    _bars2 = ax2.bar(range(len(init_times)), init_times, tick_label=labels, color=colors)
    ax2.set_ylabel("Init Time (s) - Log Scale")
    ax2.set_title("Dataset Initialization Time")
    ax2.grid(visible=True, which="both", ls="-", alpha=0.2)

    for i, v in enumerate(init_times):
        ax2.text(i, v, f"{v:.2f}s", ha="center", va="bottom")

    memory_usage = df.groupby("Dataset")["Dataset Init Memory (MB)"].first()
    labels = [x.replace("Dataset", "") for x in memory_usage.index]
    colors = [color_map[x] for x in memory_usage.index]
    _bars3 = ax3.bar(range(len(memory_usage)), memory_usage, tick_label=labels, color=colors)
    ax3.set_ylabel("Memory Usage (MB) - Log Scale")
    ax3.set_title("Dataset Memory Usage")
    ax3.grid(visible=True, which="both", ls="-", alpha=0.2)

    for i, v in enumerate(memory_usage):
        ax3.text(i, v, f"{v:.0f}MB", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig("benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def benchmark_datasets(  # noqa: PLR0913 # Too many arguments
    dataset_classes: list[type[torch.utils.data.Dataset]],
    dataset_params: list[dict[str, Any]],
    batch_sizes: list[int],
    num_batches: int = 100,
    num_runs: int = 3,
    n_workers: int = 1,
) -> pd.DataFrame:
    """
    Benchmark different dataset implementations with proper memory cleanup.

    Parameters
    ----------
    dataset_classes : List[Type[torch.utils.data.Dataset]]
        List of dataset classes to benchmark.
    dataset_params : List[Dict[str, Any]]
        List of parameter dictionaries for initializing each dataset class.
    batch_sizes : List[int]
        List of batch sizes to test.
    num_batches : int
        Number of batches to process in each run.
    num_runs : int
        Number of times to run each configuration for averaging results.
    n_workers : int
        Number of worker processes for data loading.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the benchmarking results.
    """
    results = []

    # Create alphabet and collator for benchmarking
    alphabet = Alphabet()
    collator = Collator(alphabet)

    def _make_loader(
        dataset: torch.utils.data.Dataset, batch_size: int, *, shuffle: bool = False
    ) -> tuple[DataLoader, float]:
        start_time = time.time()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collator,
            pin_memory=True,
            num_workers=n_workers,
            shuffle=shuffle,
        )
        loader_creation_time = time.time() - start_time
        return loader, loader_creation_time

    # Get baseline memory usage
    baseline_memory = get_current_memory()
    logger.info(f"Baseline memory usage: {baseline_memory:.2f} MB")

    for dataset_class, params in zip(dataset_classes, dataset_params, strict=False):
        # Force cleanup before each dataset
        cleanup_memory()

        dataset_name = dataset_class.__name__
        logger.info(f"Benchmarking {dataset_name}...")

        # Record memory before dataset initialization
        pre_init_memory = get_current_memory()

        # initialization time
        start_time = time.time()
        dataset = dataset_class(**params)
        dataset_init_time = time.time() - start_time

        # Calculate actual memory used by dataset
        post_init_memory = get_current_memory()
        dataset_init_mem = post_init_memory - pre_init_memory

        logger.info(f"{dataset_name} initialized in {dataset_init_time:.4f} seconds.")
        logger.info(f"{dataset_name} memory usage: {dataset_init_mem:.2f} MB")

        for batch_size in batch_sizes:
            # Force cleanup before each batch size test
            cleanup_memory()

            loader, loader_creation_time = _make_loader(dataset, batch_size)

            batch_times = []

            for run in range(num_runs):
                logger.info(f"Running {dataset_name} with batch size {batch_size}, run {run + 1}/{num_runs}...")
                start_time = time.time()

                for i, batch in enumerate(loader):
                    if i >= num_batches:
                        break

                    # Clear batch from memory
                    del batch

                end_time = time.time()

                batch_time = (end_time - start_time) / num_batches

                batch_times.append(batch_time)

                logger.info(f"Run {run + 1}: Average batch time: {batch_time:.4f} seconds")

            avg_batch_time = sum(batch_times) / len(batch_times)

            results.append(
                {
                    "Dataset": dataset_name,
                    "Batch Size": batch_size,
                    "Dataset Init Time (s)": dataset_init_time,
                    "Dataset Init Memory (MB)": dataset_init_mem,
                    "DataLoader Creation Time (s)": loader_creation_time,
                    "Average Batch Time (s)": avg_batch_time,
                }
            )
            del loader

        # Clean up dataset
        del dataset
        cleanup_memory()

    results_df = pd.DataFrame(results)
    results_df.to_csv("benchmark_results.csv", index=False)
    plot_benchmark_results(results_df)

    for dataset_name in tqdm(results_df["Dataset"].unique(), desc="Summarizing results"):
        subset = results_df[results_df["Dataset"] == dataset_name]
        logger.info(f"\n{dataset_name} Summary:")
        for _, row in subset.iterrows():
            logger.info(f"  Batch size {int(row['Batch Size'])}:")
            logger.info(f"Dataset Init Time: {row['Dataset Init Time (s)']:.4f} sec")
            logger.info(f"DataLoader Creation Time: {row['DataLoader Creation Time (s)']:.4f} sec")
            logger.info(f"Average Batch Time: {row['Average Batch Time (s)']:.4f} sec")

    return results_df


@hydra.main(version_base="1.3", config_path=str(here() / "experiments" / "io_benchmark"), config_name="benchmark")
def main(cfg: Any) -> None:
    """Main entry point for running dataset benchmarks.

    This function loads the configuration and runs benchmarks on different dataset implementations.
    It tests multiple dataset classes with various batch sizes and measures:
    - Dataset initialization time
    - DataLoader creation time
    - Average batch processing time
    - Memory usage

    Args:
        cfg: Hydra configuration object containing:
            - dataset_params: List of parameter dicts for each dataset class
            - batch_sizes: List of batch sizes to test
            - compute.n_workers: Number of DataLoader workers
            - num_batches: Number of batches to process per run
            - num_runs: Number of benchmark runs to average over

    The results are saved to benchmark_results.csv and visualized in plots.
    """
    dataset_classes = [
        SpectraDataset,
        SpectraIterableDataset,
        UniformSpectraDataset,
    ]
    assert len(dataset_classes) == len(cfg.dataset_params), (
        "Number of dataset classes and dataset parameters must match"
    )
    for params in cfg.dataset_params:
        if not os.path.exists(params["root_dir"]):
            raise FileNotFoundError(f"Dataset directory not found: {params['root_dir']}")
        logger.info(f"Files in root_dir ({params['root_dir']}): {len(os.listdir(params['root_dir']))}")

    results_df = benchmark_datasets(
        dataset_classes=dataset_classes,
        dataset_params=cfg.dataset_params,
        batch_sizes=list(cfg.batch_sizes),
        n_workers=cfg.compute.n_workers,
        num_batches=cfg.num_batches,
        num_runs=cfg.num_runs,
    )
    results_df.to_csv("benchmark_results.csv", index=False)


if __name__ == "__main__":
    main()
