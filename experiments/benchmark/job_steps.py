"""Sequential benchmark operations executed within one Submitit allocation."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.benchmark import export_psm
from experiments.benchmark.precursor_inputs import stage_hdf
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, load_datasets, load_models
from experiments.benchmark.score import score_competitor
from experiments.benchmark.score_alphanovo_subset import score_prediction_directory
from experiments.benchmark.staging import bench_root, metrics_path, prediction_dir
from external_model_evals.alphanovo import load_alphabet_contract

ROOT = Path(__file__).resolve().parents[2]
app = typer.Typer(add_completion=False)


def _run(module: str, *arguments: str) -> None:
    assert module.startswith("experiments.benchmark.")
    assert all(isinstance(argument, str) for argument in arguments)
    subprocess.run([sys.executable, "-m", module, *arguments], check=True)  # noqa: S603


@app.callback()
def logging() -> None:
    """Write workflow diagnostics beside the Submitit output."""
    configure_logging(ROOT / "logs" / "benchmark_workflows.log")


@app.command()
def score(
    model_name: str,
    benchmark: str,
    runtag: str = DEFAULT_RUNTAG,
    *,
    force: bool = False,
    export: bool = False,
) -> None:
    """Score one model and optionally export its peptide-spectrum matches."""
    model = load_models(CFG / "models.yaml")[model_name]
    dataset = load_datasets(CFG / "datasets.yaml")[benchmark]
    root = bench_root(runtag)
    predictions = prediction_dir(root, model.name, dataset.key)
    if model.kind == "alphanovo":
        contract = model.alphabet_contract_for(dataset.key)
        if contract is None or dataset.hdf_dir is None:
            raise ValueError(f"{model.name}/{dataset.key} requires HDF references and a saved alphabet contract")
        counts = score_prediction_directory(
            predictions, dataset.hdf_dir, load_alphabet_contract(contract), reference_repair=dataset.reference_repair
        )
        logger.info("Scored {} spectra in {} strata", sum(counts.values()), len(counts))
    else:
        score_competitor(model, dataset, predictions, metrics_path(root, f"{model.name}_{dataset.key}"), force=force)
    if export:
        export_psm.main(model.name, dataset.key, runtag)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def build_ptm(source: Path, output: Path, ctx: typer.Context) -> None:
    """Build and verify all PTM strata before releasing the allocation."""
    _run("experiments.benchmark.build_ptm_holdout_cell", "build", str(source), str(output), *ctx.args)
    _run("experiments.benchmark.build_ptm_holdout_cell", "verify", str(output))


@app.command()
def species(benchmark: str, name: str, runtag: str = DEFAULT_RUNTAG) -> None:
    """Skip complete species artifacts and run the exact remaining inference task."""
    assert name
    assert Path(name).name == name
    assert benchmark in load_datasets(CFG / "datasets.yaml")
    output = prediction_dir(bench_root(runtag), "AlphaNovo", benchmark) / name
    if all((output / f"{name}_{suffix}.csv").is_file() for suffix in ("predictions", "metrics")):
        logger.info("Already complete: {}/{}", benchmark, name)
        return
    _run("experiments.benchmark.submit", "dispatch", f"AlphaNovo:{benchmark}:{name}", "--runtag", runtag)


@app.command()
def derive_subsets(
    model: str, suite: Path = typer.Option(..., help="Benchmark suite containing native predictions.")
) -> None:
    """Derive every registered prediction subset for one model."""
    datasets = load_datasets(CFG / "datasets.yaml")
    registered_model = load_models(CFG / "models.yaml")[model]
    selected = [
        dataset
        for dataset in datasets.values()
        if not dataset.allows_direct_inference and registered_model.applies_to(dataset.key)
    ]
    if not selected:
        logger.info("No derived benchmarks apply to {}", model)
    for dataset in selected:
        assert dataset.source_cell is not None
        _run(
            "experiments.benchmark.deleak_v2",
            "subset-predictions",
            model,
            str(suite / "predictions" / model / dataset.source_cell),
            str(suite / "predictions" / model / dataset.key),
            "--manifest",
            str(suite / "manifests" / dataset.key / "manifest.csv"),
            "--audit",
            str(suite / "manifests" / dataset.key / "audits" / f"{model}.csv"),
        )


@app.command()
def render(suite: Path, workers: int = 64) -> None:
    """Render all panels, then assemble links to the complete figure family."""
    assert workers > 0
    assert suite.name.startswith("suite_")
    _run(
        "experiments.benchmark.figures",
        "all",
        "--figure-dir",
        str(suite / "report/figures"),
        "--curve-dir",
        str(suite / "report/figures/precision-curves"),
        "--bootstrap-root",
        str(suite / "bootstrap/results/spectrum"),
        "--pooled-regime-root",
        str(suite / "bootstrap/results/regime"),
        "--supplementary-dir",
        "outputs/supplementary_figures",
        "--workers",
        str(workers),
    )
    _run("experiments.benchmark.compositing_bundle", "--runtag", suite.name.removeprefix("suite_"))


@app.command()
def ptm_finalize(runtag: str = DEFAULT_RUNTAG, workers: int = 6, *, score_first: bool = True) -> None:
    """Report prediction gaps, score available strata and render the PTM family."""
    assert workers > 0
    dataset = load_datasets(CFG / "datasets.yaml")["ptm_holdout"]
    root = bench_root(runtag)
    expected = len(list(dataset.mgf_dir.glob("*.mgf")))
    assert expected > 0
    for model in load_models(CFG / "models.yaml").values():
        if model.applies_to(dataset.key):
            directory = prediction_dir(root, model.name, dataset.key)
            observed = sum(path.suffix != ".log" for path in directory.glob("*"))
            logger.info(
                "{} {}: {} / {} prediction artifacts",
                "OK" if observed >= expected else "GAP",
                model.name,
                observed,
                expected,
            )
    if score_first:
        _run("experiments.benchmark.score_cell", dataset.key, "--runtag", runtag, "--workers", str(workers))
        score("AlphaNovo", dataset.key, runtag, force=True)
    _run("experiments.benchmark.aggregate_suite", "--runtag", runtag, "--no-aggregate-only")
    _run(
        "experiments.benchmark.ptm_holdout_panels",
        "--out-dir",
        str(ROOT / "outputs/supplementary_figures/ptm_holdout_v083"),
    )


@app.command()
def ablate(mode: str, species: str, suite: Path, source: Path, checkpoint: Path, dataset: Path) -> None:  # noqa: PLR0913
    """Decode an acquisition-only cohort using the chosen precursor constraint."""
    assert mode in {"ppm", "window"}
    assert Path(species).name == species
    hdf = dataset / "hdf" / f"{species}.hdf"
    if not hdf.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("ablation input HDF and checkpoint must exist")
    output = suite / "ablation_precursor_match_mode" / mode / species
    with tempfile.TemporaryDirectory(prefix="alphanovo-ablation-") as directory:
        staged = stage_hdf(hdf, Path(directory) / hdf.name)
        argv = [
            str(source / ".venv/bin/python"),
            "scripts/inference.py",
            f"hydra.run.dir={output}.hydra",
            f"inference.model.checkpoint={checkpoint}",
            f"inference.peak_path={staged}",
            f"inference.output_path={output}",
            f"inference.precursor_match_mode={mode}",
            "inference.save_speclib=false",
            "inference.compute_metrics=false",
            "preprocessing.min_sequence_coverage=0",
            "model.varlen=false",
            "model.prediction_method=constrained",
            "model.n_beams=10",
            "model.num_return_sequences=1",
            "data.dataset_type=in_memory",
            "training.multi_objective.enabled=true",
            "loaders.val_batch_size=32",
            "logs.wandb.enable=false",
            "logs.comet.enable=false",
        ]
        subprocess.run(argv, cwd=source, env={**os.environ, "PYTHONPATH": str(source)}, check=True)  # noqa: S603


@app.command()
def scratch() -> None:
    """Inspect compute-node scratch filesystems and measure a private temporary write."""
    logger.info(
        "node={} partition={} TMPDIR={}",
        socket.gethostname(),
        os.environ.get("SLURM_JOB_PARTITION"),
        os.environ.get("TMPDIR"),
    )
    candidates = ("/tmp", "/var/tmp", "/scratch", "/scratch/local", "/local", "/localscratch", "/ssd", "/nvme")  # noqa: S108 - inspect existing filesystems
    for name in candidates:
        path = Path(name)
        if path.is_dir():
            logger.info("{}: {} writable={}", path, shutil.disk_usage(path), os.access(path, os.W_OK))
    subprocess.run(["df", "-hT"], check=True)  # noqa: S607
    with tempfile.TemporaryDirectory(prefix="scratch-probe-", dir="/tmp") as directory:
        subprocess.run(["dd", "if=/dev/zero", f"of={directory}/probe", "bs=1M", "count=256", "conv=fsync"], check=True)  # noqa: S603, S607


if __name__ == "__main__":
    app()
