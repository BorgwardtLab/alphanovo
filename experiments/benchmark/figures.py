"""Regenerate benchmark figure bundles without building the HTML report.

``experiments.benchmark.report`` owns the figure catalog, but its entry point
always renders ``report.html`` alongside it. This module exposes the figure
half on its own so a panel can be re-exported after a plotting change without
paying for, or producing, the report.
"""

import multiprocessing
import time
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer

from experiments.benchmark.gallery_data import load_bootstrap_evidence
from experiments.benchmark.gallery_figures import POOLED_REGIME, bar_legend_statuses, plot_bar_legend, plot_model_bars
from experiments.benchmark.plotting import export_figure_bundle, ordered_models
from experiments.benchmark.registry import DEFAULT_RUNTAG
from experiments.benchmark.report import (
    _exclude_bootstrap_metrics,
    _resolve_regime_root,
    aggregate_dataset_intervals,
    build_figure_catalog,
    build_table,
    discover_bootstrap_prefixes,
    load_pooled_regime_evidence,
    reconcile_direct_intervals,
)
from experiments.benchmark.score import HEADLINE_METRICS
from experiments.benchmark.species_precision_curves import main as render_curves
from experiments.benchmark.staging import bench_root

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Export benchmark figure bundles.")


def _dataset_species(table: pd.DataFrame) -> dict[str, list[str]]:
    """Map each dataset cell to its observed species, in a stable order."""
    return {
        str(dataset): sorted(table.loc[table["dataset"].eq(dataset), "species"].dropna().astype(str).unique())
        for dataset in sorted(table["dataset"].dropna().unique())
    }


@app.command("bars")
def bars(
    summary: Path = typer.Option(..., "--summary", help="Direct bootstrap summary CSV."),
    figure_dir: Path = typer.Option(..., "--figure-dir", help="Destination for the PDF and PNG bundles."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, "--runtag", help="Suite run tag selecting the benchmark root."),
) -> None:
    """Export one model-bar panel per dataset, species and metric, plus each cell's key."""
    table = build_table(bench_root(runtag))
    direct = pd.read_csv(summary)
    exported = 0
    for dataset, species_order in _dataset_species(table).items():
        for species in species_order:
            for metric in HEADLINE_METRICS:
                figure = plot_model_bars(direct, table, dataset, species, metric)
                export_figure_bundle(figure, f"gallery_{dataset}_{species}_{metric}_model_bars", figure_dir)
                plt.close(figure)
                exported += 1
        models = ordered_models(table.loc[table["dataset"].eq(dataset), "model"].dropna())
        key = plot_bar_legend(models, bar_legend_statuses(direct, table, dataset, species_order))
        export_figure_bundle(key, f"gallery_{dataset}_bar_legend", figure_dir)
        plt.close(key)
        exported += 1
    typer.echo(f"exported {exported} bar figures to {figure_dir}")


@app.command("catalog")
def catalog(  # noqa: PLR0913 - each catalog input stays an explicit CLI option
    figure_dir: Path = typer.Option(..., "--figure-dir", help="Destination for the PDF and PNG bundles."),
    bootstrap_root: Path = typer.Option(..., "--bootstrap-root", help="Root of dataset/species bootstrap bundles."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, "--runtag", help="Suite run tag selecting the benchmark root."),
    supplementary_dir: Path = typer.Option(None, "--supplementary-dir", help="Migrated supplementary bundles."),
    pooled_regime_root: Path = typer.Option(None, "--pooled-regime-root", help="Root of dataset/regime bundles."),
    exclude_bootstrap_metric: list[str] = typer.Option(None, "--exclude-bootstrap-metric"),
    workers: int = typer.Option(8, "--workers", help="Processes building and writing panels."),
) -> None:
    """Export the full publication and gallery catalog, skipping the HTML report."""
    root = bench_root(runtag)
    table = build_table(root)
    species = _dataset_species(table)
    evidence = _exclude_bootstrap_metrics(
        load_bootstrap_evidence(discover_bootstrap_prefixes(bootstrap_root, species)),
        exclude_bootstrap_metric or (),
    )
    table = reconcile_direct_intervals(table, evidence.direct)
    regime_root = _resolve_regime_root(pooled_regime_root, bootstrap_root)
    figures = build_figure_catalog(
        table,
        root,
        figure_dir,
        supplementary_dir,
        bootstrap_evidence=evidence,
        aggregate_intervals=aggregate_dataset_intervals(
            evidence,
            species,
            macro_prefixes={dataset: root / "metrics/bootstrap" / f"{dataset}_macro" for dataset in species},
        ),
        dataset_species=species,
        pooled_evidence=load_pooled_regime_evidence(regime_root, "five_deleaked", [POOLED_REGIME]),
        workers=workers,
    )
    typer.echo(f"exported {len(figures)} catalog figures to {figure_dir}")


@app.command("all")
def render_all(  # noqa: PLR0913 - the union of both pipelines' inputs stays explicit
    figure_dir: Path = typer.Option(..., "--figure-dir", help="Destination for the catalog bundles."),
    bootstrap_root: Path = typer.Option(..., "--bootstrap-root", help="Root of dataset/species bootstrap bundles."),
    curve_dir: Path = typer.Option(..., "--curve-dir", help="Destination for the precision-curve bundles."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, "--runtag", help="Suite run tag selecting the benchmark root."),
    supplementary_dir: Path = typer.Option(None, "--supplementary-dir", help="Migrated supplementary bundles."),
    pooled_regime_root: Path = typer.Option(None, "--pooled-regime-root", help="Root of dataset/regime bundles."),
    exclude_bootstrap_metric: list[str] = typer.Option(None, "--exclude-bootstrap-metric"),
    workers: int = typer.Option(16, "--workers", help="Processes per pipeline; both run at once."),
) -> None:
    """Render the catalog and the precision curves at the same time.

    The two pipelines share no mutable state and write to separate directories, so the wall time is
    the slower of the pair rather than their sum. They do share the band cache, whose writes go
    through an atomic rename, so a concurrent reader sees either the old entry or the new one.

    Run cold, both pipelines bootstrap the same curves and duplicate that work; the win arrives once
    ``BENCHMARK_PR_BAND_CACHE`` is set and warm, which is also when it matters most.
    """
    assert workers >= 1, "worker count must be positive"
    context = multiprocessing.get_context("fork")
    jobs = {
        "catalog": context.Process(
            target=catalog,
            kwargs={
                "figure_dir": figure_dir,
                "bootstrap_root": bootstrap_root,
                "runtag": runtag,
                "supplementary_dir": supplementary_dir,
                "pooled_regime_root": pooled_regime_root,
                "exclude_bootstrap_metric": exclude_bootstrap_metric,
                "workers": workers,
            },
        ),
        "curves": context.Process(
            target=render_curves,
            kwargs={
                "source_root": bench_root(runtag),
                "maximal_root": None,
                "output_dir": curve_dir,
                "n_points": 400,
                "workers": workers,
            },
        ),
    }
    started = time.perf_counter()
    for job in jobs.values():
        job.start()
    for job in jobs.values():
        job.join()
    # Fail loudly and name the pipeline: a half-rendered figure set that exits 0 is worse than one
    # that never finished, because the stale half looks current.
    failed = {name: job.exitcode for name, job in jobs.items() if job.exitcode != 0}
    if failed:
        raise RuntimeError(f"figure pipelines failed: {failed}")
    typer.echo(f"rendered the catalog and the precision curves in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    app()
