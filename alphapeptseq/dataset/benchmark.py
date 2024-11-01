import os
import time
from typing import Any, Dict, List, Type

import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader

from alphapeptseq.dataset.dataset import SpectraDataset, UniformSpectraDataset
from alphapeptseq.dataset.utils import custom_collate


def plot_benchmark_results(df: pd.DataFrame):
    unique_datasets = df["Dataset"].unique()
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = dict(zip(unique_datasets, default_colors[: len(unique_datasets)]))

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
    ax1.grid(True)
    ax1.legend()

    init_times = df.groupby("Dataset")["Dataset Init Time (s)"].first()
    labels = [x.replace("Dataset", "") for x in init_times.index]
    colors = [color_map[x] for x in init_times.index]
    _bars2 = ax2.bar(
        range(len(init_times)), init_times, tick_label=labels, color=colors
    )
    ax2.set_yscale("log")
    ax2.set_ylabel("Init Time (s) - Log Scale")
    ax2.set_title("Dataset Initialization Time")
    ax2.grid(True, which="both", ls="-", alpha=0.2)

    for i, v in enumerate(init_times):
        ax2.text(i, v, f"{v:.2f}s", ha="center", va="bottom")

    memory_usage = df.groupby("Dataset")["Dataset Init Memory (MB)"].first()
    labels = [x.replace("Dataset", "") for x in memory_usage.index]
    colors = [color_map[x] for x in memory_usage.index]
    _bars3 = ax3.bar(
        range(len(memory_usage)), memory_usage, tick_label=labels, color=colors
    )
    ax3.set_yscale("log")
    ax3.set_ylabel("Memory Usage (MB) - Log Scale")
    ax3.set_title("Dataset Memory Usage")
    ax3.grid(True, which="both", ls="-", alpha=0.2)

    for i, v in enumerate(memory_usage):
        ax3.text(i, v, f"{v:.0f}MB", ha="center", va="bottom")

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
    Benchmark different dataset implementations.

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

    def _make_loader(dataset, batch_size, shuffle=False):
        start_time = time.time()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=custom_collate,
            pin_memory=True,
            num_workers=n_workers,
            shuffle=shuffle,
        )
        loader_creation_time = time.time() - start_time
        return loader, loader_creation_time

    for dataset_class, params in zip(dataset_classes, dataset_params):
        dataset_name = dataset_class.__name__

        # initialization time
        start_time = time.time()
        dataset = dataset_class(**params)
        dataset_init_time = time.time() - start_time

        process = psutil.Process()
        mem_info = process.memory_info()
        dataset_init_mem = mem_info.rss / (1024**2)  # MB

        print(f"{dataset_name} initialized in {dataset_init_time:.4f} seconds.")
        print(
            f"{dataset_name} initialization peak memory usage: {dataset_init_mem:.2f} MB."
        )

        for batch_size in batch_sizes:
            loader, loader_creation_time = _make_loader(dataset, batch_size)

            # memory usage during DataLoader creation
            mem_info = process.memory_info()
            loader_creation_mem = mem_info.rss / (1024**2)  # Convert to MB

            print(
                f"{dataset_name} DataLoader created with batch size {batch_size} in {loader_creation_time:.4f} seconds."
            )
            print(
                f"DataLoader creation peak memory usage: {loader_creation_mem:.2f} MB."
            )

            batch_times = []
            peak_memory_usages = []

            for run in range(num_runs):
                print(
                    f"Running {dataset_name} with batch size {batch_size}, run {run + 1}/{num_runs}..."
                )
                start_time = time.time()

                mem_usage_samples = []
                for i, batch in enumerate(loader):
                    if i >= num_batches:
                        break
                    mem_info = process.memory_info()
                    mem_usage_samples.append(mem_info.rss / (1024**2))  # Convert to MB
                end_time = time.time()

                batch_time = (end_time - start_time) / num_batches
                peak_memory = max(mem_usage_samples) if mem_usage_samples else 0

                batch_times.append(batch_time)
                peak_memory_usages.append(peak_memory)

                print(
                    f"Run {run + 1}: Average batch time: {batch_time:.4f} seconds, Peak memory usage: {peak_memory:.2f} MB."
                )

            avg_batch_time = sum(batch_times) / len(batch_times)
            avg_peak_memory = sum(peak_memory_usages) / len(peak_memory_usages)

            results.append(
                {
                    "Dataset": dataset_name,
                    "Batch Size": batch_size,
                    "Dataset Init Time (s)": dataset_init_time,
                    "Dataset Init Memory (MB)": dataset_init_mem,
                    "DataLoader Creation Time (s)": loader_creation_time,
                    "DataLoader Creation Memory (MB)": loader_creation_mem,
                    "Average Batch Time (s)": avg_batch_time,
                    "Average Peak Memory (MB)": avg_peak_memory,
                }
            )

            print(
                f"{dataset_name} - Batch size {batch_size}: {avg_batch_time:.4f} seconds per batch, Average peak memory usage: {avg_peak_memory:.2f} MB."
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv("benchmark_results.csv", index=False)

    plot_benchmark_results(results_df)

    for dataset_name in results_df["Dataset"].unique():
        subset = results_df[results_df["Dataset"] == dataset_name]
        print(f"\n{dataset_name} Summary:")
        for _, row in subset.iterrows():
            print(f"  Batch size {int(row['Batch Size'])}:")
            print(f"    Dataset Init Time: {row['Dataset Init Time (s)']:.4f} sec")
            print(
                f"    DataLoader Creation Time: {row['DataLoader Creation Time (s)']:.4f} sec"
            )
            print(f"    Average Batch Time: {row['Average Batch Time (s)']:.4f} sec")
            print(
                f"    Average Peak Memory Usage: {row['Average Peak Memory (MB)']:.2f} MB"
            )

    return results_df


if __name__ == "__main__":
    dataset_classes = [UniformSpectraDataset, SpectraDataset]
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
                f"Files in root_dir ({params['root_dir']}): {os.listdir(params['root_dir'])}"
            )

    batch_sizes = [32, 64, 128, 256, 512, 1024]
    results_df = benchmark_datasets(dataset_classes, dataset_params, batch_sizes)
