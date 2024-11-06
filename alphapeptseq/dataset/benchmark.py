import gc
import os
import time
from typing import Any, Dict, List, Type

import lightning
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader

from alphapeptseq.dataset.dataset import SpectraDataset, SpectraIterableDataset
from alphapeptseq.dataset.utils import custom_collate

lightning.seed_everything(42, workers=True)


def cleanup_memory():
    """Force cleanup of memory between dataset runs."""
    # Delete any CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Force garbage collection
    gc.collect()

    # Sleep briefly to allow OS to reclaim memory
    time.sleep(1)


def get_current_memory():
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


def plot_benchmark_results(df: pd.DataFrame):
    unique_datasets = df["Dataset"].unique()
    batch_sizes = sorted(df["Batch Size"].unique())
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = dict(zip(unique_datasets, default_colors[: len(unique_datasets)]))

    # Create a figure with three subplots
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))

    # Plot 1: Time Until First Batch (bar chart)
    ax1 = axs[0]
    width = 0.35  # Width of the bars
    x = np.arange(len(batch_sizes))
    for idx, dataset in enumerate(unique_datasets):
        dataset_data = df[df["Dataset"] == dataset].sort_values("Batch Size")
        times = dataset_data["Time Until First Batch (s)"]
        ax1.bar(
            x + idx * width,
            times,
            width=width,
            label=dataset.replace("Dataset", ""),
            color=color_map[dataset],
            align="edge",
        )
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Time Until First Batch (s)")
    ax1.set_title("Time Until First Batch")
    ax1.set_xticks(x + width / 2)
    ax1.set_xticklabels(batch_sizes)
    ax1.grid(True)
    ax1.legend()

    # Plot 2: Average Batch Time vs Batch Size (line plot)
    ax2 = axs[1]
    for dataset in unique_datasets:
        dataset_data = df[df["Dataset"] == dataset].sort_values("Batch Size")
        label = dataset.replace("Dataset", "")
        ax2.plot(
            dataset_data["Batch Size"],
            dataset_data["Average Batch Time (s)"],
            marker="o",
            label=label,
            color=color_map[dataset],
        )
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Average Batch Time (s)")
    ax2.set_title("Average Batch Time vs Batch Size")
    ax2.grid(True)
    ax2.legend()

    # Plot 3: Memory Usage Until First Batch (bar chart)
    ax3 = axs[2]
    for idx, dataset in enumerate(unique_datasets):
        dataset_data = df[df["Dataset"] == dataset].sort_values("Batch Size")
        memory_usages = dataset_data["Memory Usage Until First Batch (MB)"]
        ax3.bar(
            x + idx * width,
            memory_usages,
            width=width,
            label=dataset.replace("Dataset", ""),
            color=color_map[dataset],
            align="edge",
        )
    ax3.set_xlabel("Batch Size")
    ax3.set_ylabel("Memory Usage Until First Batch (MB)")
    ax3.set_title("Memory Usage Until First Batch")
    ax3.set_xticks(x + width / 2)
    ax3.set_xticklabels(batch_sizes)
    ax3.grid(True)
    ax3.legend()

    plt.tight_layout()
    plt.savefig("benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def benchmark_datasets(
    dataset_classes: List[Type[torch.utils.data.Dataset]],
    dataset_params: List[Dict[str, Any]],
    batch_sizes: List[int],
    num_batches: int = 100,
    num_runs: int = 3,
    n_workers: int = 1,
):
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

    # Get baseline memory usage
    cleanup_memory()
    baseline_memory = get_current_memory()
    print(f"Baseline memory usage: {baseline_memory:.2f} MB")

    for dataset_class, params in zip(dataset_classes, dataset_params):
        # Force cleanup before each dataset
        cleanup_memory()

        dataset_name = dataset_class.__name__
        print(f"\nBenchmarking {dataset_name}...")

        for batch_size in batch_sizes:
            # Force cleanup before each batch size test

            batch_times = []
            time_until_first_batch_list = []
            memory_usage_until_first_batch_list = []

            for run in range(num_runs):
                print(
                    f"Running {dataset_name} with batch size {batch_size}, run {run + 1}/{num_runs}..."
                )
                # Record time and memory before dataset initialization
                pre_init_time = time.time()
                pre_init_memory = get_current_memory()
                lightning.seed_everything(42, workers=True)
                # Initialize dataset
                dataset = dataset_class(**params)

                # Create DataLoader
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    collate_fn=custom_collate,
                    pin_memory=True,
                    num_workers=n_workers,
                    shuffle=False,
                )

                # Start iterating over loader to get first batch
                for i, batch in enumerate(loader):
                    if i >= num_batches:
                        break

                    if i == 0:
                        time_until_first_batch = time.time() - pre_init_time
                        post_first_batch_memory = get_current_memory()
                        memory_usage_until_first_batch = max(
                            post_first_batch_memory - pre_init_memory, 0
                        )
                        # Start timing for subsequent batches
                        start_batches_time = time.time()
                    # Clear batch from memory
                    del batch

                # End time after processing batches
                end_batches_time = time.time()

                # Calculate average batch processing time excluding first batch
                total_time_for_batches = end_batches_time - start_batches_time
                num_batches_excl_first = num_batches - 1 if num_batches > 1 else 1
                avg_batch_time = total_time_for_batches / num_batches_excl_first

                batch_times.append(avg_batch_time)
                time_until_first_batch_list.append(time_until_first_batch)
                memory_usage_until_first_batch_list.append(
                    memory_usage_until_first_batch
                )

                print(f"Run {run + 1}:")
                print(f"  Time until first batch: {time_until_first_batch:.4f} seconds")
                print(
                    f"  Average batch time (excluding first batch): {avg_batch_time:.4f} seconds"
                )
                print(
                    f"  Memory usage until first batch: {memory_usage_until_first_batch:.2f} MB"
                )

                # Clean up for this run
                del loader
                del dataset
                cleanup_memory()

            # Compute average metrics over runs
            avg_time_until_first_batch = sum(time_until_first_batch_list) / len(
                time_until_first_batch_list
            )
            avg_batch_time = sum(batch_times) / len(batch_times)
            avg_memory_usage_until_first_batch = sum(
                memory_usage_until_first_batch_list
            ) / len(memory_usage_until_first_batch_list)

            results.append(
                {
                    "Dataset": dataset_name,
                    "Batch Size": batch_size,
                    "Time Until First Batch (s)": avg_time_until_first_batch,
                    "Memory Usage Until First Batch (MB)": avg_memory_usage_until_first_batch,
                    "Average Batch Time (s)": avg_batch_time,
                }
            )

        # Clean up after all batch sizes for this dataset
        cleanup_memory()

    results_df = pd.DataFrame(results)
    results_df.to_csv("benchmark_results.csv", index=False)
    plot_benchmark_results(results_df)

    for dataset_name in results_df["Dataset"].unique():
        subset = results_df[results_df["Dataset"] == dataset_name]
        print(f"\n{dataset_name} Summary:")
        for _, row in subset.iterrows():
            print(f"  Batch size {int(row['Batch Size'])}:")
            print(
                f"    Time Until First Batch: {row['Time Until First Batch (s)']:.4f} sec"
            )
            print(f"    Average Batch Time: {row['Average Batch Time (s)']:.4f} sec")
            print(
                f"    Memory Usage Until First Batch: {row['Memory Usage Until First Batch (MB)']:.2f} MB"
            )

    return results_df


if __name__ == "__main__":
    dataset_classes = [SpectraDataset, UniformSpectraDataset]
    dataset_params = [
        {"root_dir": "data/subset/training"},
        {"root_dir": "data/subset/training"},
    ]

    for params in dataset_params:
        if not os.path.exists(params["root_dir"]):
            raise FileNotFoundError(
                f"Dataset directory not found: {params['root_dir']}"
            )
        else:
            print(
                f"Files in root_dir ({params['root_dir']}): {len(os.listdir(params['root_dir']))}"
            )

    batch_sizes = [256, 512, 1024]
    results_df = benchmark_datasets(
        dataset_classes,
        dataset_params,
        batch_sizes,
        n_workers=2,
        num_runs=1,
    )
