"""Measure AlphaNovo decoding speed on one machine with the protocol of PR #347.

``frontier`` repeats the timing protocol of the shared speed-frontier reference
(``/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/speed_frontier/README.md``): every species of a
nested subset is decoded by its own ``scripts/inference.py`` process, timed from launch to the last write of
its predictions CSV. One discarded warm-up pass is followed by interleaved small and large passes, and the
throughput of a pair is differential, (n_large - n_small) / (t_large - t_small), so that model loading and
other fixed costs cancel.

``quick`` loads the model once and times only the Lightning prediction loop on one input, which is the
"prediction-loop spectra/s" column of the reference report. It is fast enough to compare many settings, and
writes the top-ranked predictions so that two settings can be compared spectrum by spectrum. With labelled
input it also computes the dataset metrics.
"""

import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pandas as pd
import torch
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.runtime.controller import ModelController
from alphanovo.runtime.mixins import DATASET_METRIC_COLUMNS
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED, format_metrics
from alphanovo.utils.prediction_speclib_writer import decode_prediction_table

app = typer.Typer(add_completion=False)

SPECIES = ("Chromera_Velia", "N_crassa", "Oryzias_latipes", "Phaeodactylum_tricornutum")

# Decoding of the speed-frontier reference (beam_pareto/timings/K10/overrides.txt) without its hardware, speed
# and path settings, which every measurement sets itself.
REFERENCE_DECODING = [
    "data.dataset_type=in_memory",
    "model.prediction_method=constrained",
    "model.use_constraints=false",
    "model.do_sample=false",
    "model.decode_direction=c_to_n",
    "model.varlen=false",
    "model.use_kv_cache=true",
    "model.top_match=1",
    "training.seed.random_seed=3407",
    "inference.precursor_match_mode=window",
    "inference.isotope_error_range=[0,1]",
    "inference.min_peptide_len=6",
    "preprocessing.min_intensity=0.0",
    "preprocessing.min_sequence_coverage=0",
    "inference.save_speclib=false",
    "training.multi_objective.enabled=false",
    "logs.wandb.enable=false",
    "logs.comet.enable=false",
]


def count_spectra(path: Path) -> int:
    """Return the number of spectra in a speclib HDF."""
    with h5py.File(path, "r") as handle:
        return len(handle["library/precursor_df/spec_idx"])


def synchronize(accelerator: str) -> None:
    """Wait for queued device work so that wall-clock timings cover it."""
    if accelerator == "mps":
        torch.mps.synchronize()
    elif accelerator == "cuda":
        torch.cuda.synchronize()


def run_species(checkpoint: Path, hdf: Path, out_dir: Path, overrides: list[str]) -> float:
    """Decode one HDF in a fresh ``scripts/inference.py`` process and return launch-to-last-write seconds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{hdf.stem}_predictions.csv"
    command = [
        "uv", "run", "--no-sync", "python", "-B", "scripts/inference.py",
        f"hydra.run.dir={out_dir}/hydra",
        f"inference.model.checkpoint={checkpoint}",
        f"inference.peak_path={hdf}",
        f"inference.output_path={out_dir}",
        f"logs.path={out_dir}/lightning",
        "inference.compute_metrics=false",
        *REFERENCE_DECODING,
        *overrides,
    ]  # fmt: skip
    start_ns = time.time_ns()
    with (out_dir / "inference.log").open("w") as log:
        subprocess.run(command, cwd=here(), stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
    return (csv.stat().st_mtime_ns - start_ns) / 1e9


def run_pass(checkpoint: Path, subsets: Path, label: str, out_dir: Path, overrides: list[str]) -> dict:
    """Decode every species of subset ``label`` and return its spectra and summed seconds."""
    seconds = 0.0
    spectra = 0
    for species in SPECIES:
        hdf = subsets / label / f"{species}.hdf"
        seconds += run_species(checkpoint, hdf, out_dir / species, overrides)
        spectra += count_spectra(hdf)
    logger.info("pass {} | {} spectra | {:.1f}s", out_dir.name, spectra, seconds)
    return {"pass": out_dir.name, "subset": label, "spectra": spectra, "seconds": seconds}


@app.command()
def frontier(  # noqa: PLR0913
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to decode with.")],
    subsets: Annotated[Path, typer.Option(help="speed_frontier/subsets/hdf with one folder per subset.")],
    out_dir: Annotated[Path, typer.Option(help="Directory for passes and the summary.")],
    small: Annotated[str, typer.Option(help="Small subset label.")] = "2500",
    large: Annotated[str, typer.Option(help="Large subset label.")] = "12000",
    repeats: Annotated[int, typer.Option(help="Interleaved small/large pairs.")] = 3,
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Hydra overrides.")] = None,
) -> None:
    """Write the differential end-to-end throughput of one setting to ``out_dir/frontier.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.add(out_dir / "frontier.log")
    overrides = list(overrides or [])
    run_pass(checkpoint, subsets, small, out_dir / "warmup", overrides)
    pairs = []
    for repeat in range(1, repeats + 1):
        small_pass = run_pass(checkpoint, subsets, small, out_dir / f"r{repeat}_{small}", overrides)
        large_pass = run_pass(checkpoint, subsets, large, out_dir / f"r{repeat}_{large}", overrides)
        rate = (large_pass["spectra"] - small_pass["spectra"]) / (large_pass["seconds"] - small_pass["seconds"])
        pairs.append({"small": small_pass, "large": large_pass, "spectra_per_second": rate})
    rates = [pair["spectra_per_second"] for pair in pairs]
    summary = {
        "overrides": overrides,
        "small": small,
        "large": large,
        "throughput_median": statistics.median(rates),
        "throughput_min": min(rates),
        "throughput_max": max(rates),
        "single_shot": pairs[0]["large"]["spectra"] / pairs[0]["large"]["seconds"],
        "pairs": pairs,
    }
    (out_dir / "frontier.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "differential spectra/s {:.2f} [{:.2f}, {:.2f}] | single-shot {:.2f}",
        summary["throughput_median"],
        summary["throughput_min"],
        summary["throughput_max"],
        summary["single_shot"],
    )


def use_prediction_order(order: str, group_spectra: int) -> None:
    """Make ``InMemoryDataset.indices_by_precursor_mass`` return the prediction order under test.

    ``mass`` keeps the repository order. ``peaks`` orders spectra by their number of peaks. ``mass_peaks`` splits
    the mass order into groups of ``group_spectra`` consecutive spectra and orders each group by peaks, so that
    a batch holds spectra of similar mass and similar padded length.
    """
    by_mass = InMemoryDataset.indices_by_precursor_mass

    def peaks(dataset: InMemoryDataset) -> np.ndarray:
        precursors = dataset.speclib_flat.precursor_df
        return (precursors["flat_frag_stop_idx"] - precursors["flat_frag_start_idx"]).to_numpy()

    def ordered(dataset: InMemoryDataset) -> np.ndarray:
        if order == "peaks":
            return np.argsort(peaks(dataset), kind="stable")
        mass_order = by_mass(dataset)
        counts = peaks(dataset)[mass_order]
        groups = [
            mass_order[start : start + group_spectra][np.argsort(counts[start : start + group_spectra], kind="stable")]
            for start in range(0, len(mass_order), group_spectra)
        ]
        return np.concatenate(groups)

    if order != "mass":
        InMemoryDataset.indices_by_precursor_mass = ordered


def use_peak_bucket(bucket: int) -> None:
    """Zero-pad the peak axis of every collated batch up to a multiple of ``bucket`` peaks, as padding peaks are."""
    collate = Collator.__call__

    def padded(self: Collator, batch: list) -> dict:
        result = collate(self, batch)
        extra = -result["spectra"].size(1) % bucket
        for name in ("spectra", "peak_features"):
            if result.get(name) is not None and extra:
                result[name] = torch.nn.functional.pad(result[name], (0, 0, 0, extra))
        return result

    if bucket > 1:
        Collator.__call__ = padded


def decode(controller: ModelController, peak_paths: list[Path], batches: int | None) -> tuple[list, float]:
    """Decode ``peak_paths``, or their first ``batches`` batches, and return the raw outputs and seconds."""
    controller.config.debug.enable = batches is not None
    controller.config.debug.limit_predict_batches = batches
    controller.release_inference_data()
    accelerator = str(controller.trainer.accelerator.__class__.__name__).lower().removesuffix("accelerator")
    synchronize(accelerator)
    predictions, elapsed = controller.predict_prepared(peak_paths)
    synchronize(accelerator)
    return predictions, elapsed.total_seconds()


@app.command()
def quick(  # noqa: PLR0913
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint to decode with.")],
    peak_paths: Annotated[list[Path], typer.Option("--peak-path", help="Speclib HDF to decode; repeat for several.")],
    out_dir: Annotated[Path, typer.Option(help="Directory for predictions, metrics and timing.")],
    spectra: Annotated[int | None, typer.Option(help="Spectra in the timed pass; all when omitted.")] = None,
    warmup_batches: Annotated[int, typer.Option(help="Batches in the untimed warm-up pass.")] = 2,
    labels: Annotated[bool, typer.Option(help="Read labels and compute dataset metrics.")] = False,  # noqa: FBT002
    reference: Annotated[Path | None, typer.Option(help="top1.parquet of a reference setting.")] = None,
    order: Annotated[str, typer.Option(help="Prediction order: mass, peaks or mass_peaks.")] = "mass",
    group_batches: Annotated[int, typer.Option(help="Batches per mass group for mass_peaks.")] = 8,
    peak_bucket: Annotated[int, typer.Option(help="Pad the peak axis to a multiple of this many peaks.")] = 1,
    overrides: Annotated[list[str] | None, typer.Option("--override", help="Hydra overrides.")] = None,
) -> None:
    """Write prediction-loop timing, top-ranked predictions and metrics of one setting to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.add(out_dir / "quick.log")
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        config = compose(
            config_name="inference",
            overrides=[
                f"inference.model.checkpoint={checkpoint}",
                f"inference.peak_path={peak_paths[0]}",
                f"inference.output_path={out_dir}",
                f"inference.compute_metrics={str(labels).lower()}",
                f"logs.path={out_dir}/logs",
                *REFERENCE_DECODING,
                *(overrides or []),
            ],
        )
    batches = None if spectra is None else math.ceil(spectra / int(config.loaders.val_batch_size))
    use_prediction_order(order, group_batches * int(config.loaders.val_batch_size))
    use_peak_bucket(peak_bucket)

    controller = ModelController(config)
    controller.prepare_inference()
    decode(controller, peak_paths, warmup_batches)
    predictions, seconds = decode(controller, peak_paths, batches)
    logger.info("prediction loop: {:.2f}s", seconds)

    frames = []
    for block in controller.prediction_blocks(predictions):
        block["peptide_modified"] = decode_prediction_table(block, controller.model.alphabet)[
            PREDICTION_COLUMN_PEPTIDE_MODIFIED
        ]
        frames.append(block)
    frame = pd.concat(frames, ignore_index=True)
    top = frame[frame["beam_rank"] == 0].reset_index(drop=True)
    keep = ["source_file", "spec_idx", "peptide_modified", "uncalibrated_score"]
    top[keep].to_parquet(out_dir / "top1.parquet", index=False)

    result = {
        "overrides": list(overrides or []),
        "order": order,
        "peak_bucket": peak_bucket,
        "accelerator": str(config.compute.accelerator),
        "precision": str(config.training.precision),
        "batch_size": int(config.loaders.val_batch_size),
        "n_beams": int(config.model.n_beams),
        "num_return_sequences": int(config.model.num_return_sequences),
        "spectra": len(top),
        "prediction_loop_seconds": round(seconds, 2),
        "prediction_loop_spectra_per_second": round(len(top) / seconds, 2),
    }
    if reference is not None:
        joined = top[keep].merge(pd.read_parquet(reference), on=["source_file", "spec_idx"], suffixes=("", "_ref"))
        result["reference"] = str(reference)
        result["top1_agreement"] = round(
            float((joined["peptide_modified"] == joined["peptide_modified_ref"]).mean()), 5
        )
        result["score_max_abs_diff"] = round(
            float((joined["uncalibrated_score"] - joined["uncalibrated_score_ref"]).abs().max()), 5
        )
    if labels:
        metric_columns = top.columns.intersection(DATASET_METRIC_COLUMNS)
        metrics = format_metrics(controller.compute_dataset_metrics(top[metric_columns]))
        metrics.to_csv(out_dir / "metrics.csv")
        result["metrics"] = {
            name: round(float(value), 5)
            for name, value in metrics["value"].items()
            if "pep" in name and ("recall" in name or "precision" in name)
        }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    logger.info("result: {}", json.dumps(result))


if __name__ == "__main__":
    app()
