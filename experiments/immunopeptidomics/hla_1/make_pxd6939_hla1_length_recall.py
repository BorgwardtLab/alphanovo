"""PXD006939 HLA-I de novo peptide recall and precision as a function of peptide length.

The class-I analogue of ``hla_2/make_pxd6939_length_recall.py``. Class-I ligands occupy a narrow 8-11mer
window, so the class-II length bins (``<=12``/``13-15``/…) collapse every peptide into a single bucket and
the committed ``eval_{model}_per_length.csv`` tables are degenerate (one ``<=12`` row). This script
therefore recomputes the metrics per *exact* peptide length straight from the ground truth and each
model's predictions, rather than reading those tables.

Recall is ``exact / n_labeled`` (a spectrum the model skipped counts as a miss). Precision is
``exact / n_predicted``. Both are keyed on the ground-truth peptide length, so the panels share an x-axis
and a denominator population; they separate only for models that decline to predict on some spectra. Pale
bars behind both panels are the labelled-spectrum population of each length, so a swing on a thin bin
cannot be mistaken for a swing that matters.

A third panel counts the unique search-engine peptides each de novo model also reports. A fourth asks whether
de novo reproduces two well-powered, non-tryptic HLA-I motifs on the same PSMs the search recovered -- see
``make_pxd6939_hla1_motif_mirror.py``. A fifth plots two confidence-matched AlphaNovo yield curves over the
shared 8--25mer universe: held-out search peptides recovered exactly and production-FASTA candidates from
unidentified spectra. Every curve coordinate uses one score cutoff calibrated to a minimum exact precision
on held-out search PSMs. Candidate eligibility is vetoed against the complete search truth, then
intersected with the audited FASTA additions produced with anchor-bag, substring, exact-reference, and
mass-equivalent filtering. Candidate precision is not inferred. Every panel is written as its own file and
the shared model legend as a sixth; panel letters are added during assembly.

Matching follows ``shared/eval_model.py``: I/L-merged, modifications stripped, top beam only, and the
labelled set restricted to the raw files shared by every compared model.

``--deleaked`` recomputes recall, precision, search recovery, motifs, and score calibration on the strict
MetaPTCM v0.8.3 construction-time holdout. The complete search truth still vetoes candidate scans and
peptides so a held-out identification cannot be relabelled as beyond-search.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
"""

from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror import top_locus_mirrors
from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import MODEL_PRED_DIRS
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    PXD006939_PER_RUN_FASTA_ROOT,
    shared_rawbases,
    variant,
)
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    count_backdrop,
    draw_order,
    model_color,
    model_marker,
    models_with_eval,
    save_legend_panel,
    save_tile,
)
from experiments.immunopeptidomics.shared.search_recovery import (
    confidence_yield_curve,
    load_fasta_additions,
    recovery_counts,
    save_recovery_and_confidence_yield_panels,
)

app = typer.Typer(add_completion=False, help=__doc__)
HLA1_LENGTH_RANGE = (8, 11)


def panel_models(*, deleaked: bool) -> list[str]:
    """Model keys with a scored eval table for this benchmark variant, in canonical panel order.

    ``MODEL_PRED_DIRS`` is the registry of every prediction directory, which is written the moment a
    model's inference campaign starts. Gating on the eval tables instead keeps a directory registered
    mid-campaign from joining a panel on a partial run set, where its denominator would not be the one
    every other model was scored against.

    Parameters
    ----------
    deleaked : bool
        Select the train/test-deleaked variant rather than the full search truth.
    """
    return models_with_eval("hla1_pxd6939", deleaked=deleaked)


def draw_length_metric(
    ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series
) -> None:
    """Plot one metric against exact peptide length, one line per model, over the bin-population backdrop.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    frames : dict[str, pd.DataFrame]
        Model key -> :func:`denovo_spectra.per_length` table.
    metric_col : str
        Column to plot, ``"recall"`` or ``"precision"``.
    title : str
        Panel title.
    counts : pd.Series
        Labelled-spectrum population per length, indexed by length in plot order. Doubles as the x order.
    """
    count_backdrop(ax, counts.to_numpy())
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("nAA")[metric_col].reindex(counts.index),
            color=model_color(model_key),
            marker=model_marker(model_key),
        )
    ax.set_xticks(list(xs), [str(v) for v in counts.index])
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def _load_scored_frames(
    gt: str, lengths: list[int], *, deleaked: bool
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    benchmark = BENCHMARKS["hla1_pxd6939"]
    shared_runs = shared_rawbases(benchmark)
    calibration_labels = ds.load_labels(gt)
    shared_labels = calibration_labels[calibration_labels["rawbase"].isin(shared_runs)]
    metrics_by_model: dict[str, pd.DataFrame] = {}
    alphanovo_predictions: pd.DataFrame | None = None

    def scored_frames(labelled: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
        nonlocal alphanovo_predictions
        for key in panel_models(deleaked=deleaked):
            predictions = ds.load_top_beam(MODEL_PRED_DIRS[key])
            if key == "alphanovo":
                alphanovo_predictions = predictions
            spectra = ds.scored_spectra(predictions, labelled, shared_runs)
            metrics_by_model[key] = ds.per_length(spectra, lengths)
            logger.info(
                f"{key}: n_labeled={int(metrics_by_model[key]['n_labeled'].sum()):,} "
                f"recall={metrics_by_model[key]['recall'].mean():.4f}"
            )
            yield key, spectra[spectra["nAA"].between(*HLA1_LENGTH_RANGE)]

    recovery = recovery_counts(scored_frames(shared_labels))
    if alphanovo_predictions is None:
        raise ValueError("AlphaNovo predictions are required for confidence-matched yield")
    denominators = {int(frame["n_labeled"].sum()) for frame in metrics_by_model.values()}
    if len(denominators) != 1:
        raise ValueError(
            f"models do not share a denominator over {len(shared_runs)} shared runs: {sorted(denominators)}"
        )
    full_search_labels = calibration_labels if gt == benchmark.gt else ds.load_labels(benchmark.gt)
    calibration_runs = set(alphanovo_predictions["rawbase"])
    calibration = ds.scored_spectra(alphanovo_predictions, calibration_labels, calibration_runs)
    additions = load_fasta_additions(PXD006939_PER_RUN_FASTA_ROOT, "hla1")
    confidence_yield = confidence_yield_curve(
        calibration,
        full_search_labels,
        alphanovo_predictions,
        additions,
    )
    logger.info(
        f"populated {len(metrics_by_model)} models over {len(shared_runs)} shared runs from the "
        f"{'deleaked' if deleaked else 'full'} ground truth"
    )
    counts = shared_labels["nAA"].value_counts().reindex(lengths, fill_value=0)
    return counts, recovery, metrics_by_model, confidence_yield


def _save_length_panels(frames: dict[str, pd.DataFrame], counts: pd.Series, name: str, suffix: str) -> list[Path]:
    written = []
    for metric, title, ylabel in (
        ("recall", "Peptide exact recall", "exact / labelled spectra"),
        ("precision", "Peptide precision", "exact / predicted spectra"),
    ):
        fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
        draw_length_metric(ax, frames, metric, title, counts)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        written.append(save_tile(fig, f"{name}_{metric}{suffix}"))
        plt.close(fig)
    return written


def _save_top_locus_mirror(gt: str, name: str, suffix: str) -> Path:
    mirrors = top_locus_mirrors(gt)
    logo_ylim = shared_mirror_ylim((up, down) for _, up, down in mirrors.values())
    fig, axes = plt.subplots(1, len(mirrors), figsize=(COL_W, COL_W * 0.48), sharey=True)
    for index, (allele, up, down) in enumerate(mirrors.values()):
        ax = axes[index]
        stats = draw_mirror_logo(
            ax,
            up,
            down,
            ylim=logo_ylim,
            tick_fs=plot_settings.axes["tick_size"],
        )
        ax.set_title(
            f"{allele}  $\\rho$={stats['similarity']:.2f}\nPSMs={int(stats['n_up']):,} / {int(stats['n_down']):,}",
            fontsize=plot_settings.axes["label_size"],
            pad=2,
        )
        if index == 0:
            ax.set_ylabel(f"bits\nsearch \u2191 / {MODEL_DISPLAY['alphanovo']} \u2193")
        logger.info(
            f"{allele}: search={int(stats['n_up']):,} de novo={int(stats['n_down']):,} rho={stats['similarity']:.3f}"
        )
    fig.supxlabel("peptide position", fontsize=plot_settings.axes["label_size"])
    fig.tight_layout()
    path = save_tile(fig, f"{name}_motif_mirror_top{suffix}")
    plt.close(fig)
    return path


@app.command()
def main(
    lengths: str = typer.Option("8,9,10,11", "--lengths", help="Comma-separated exact peptide lengths."),
    name: str = typer.Option("pxd6939_hla1", "--name", help="Basename prefix; each panel appends its own."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-I length, recovery, motif, and confidence-yield panels as standalone tiles."""
    apply_panel_style()
    want = [int(value) for value in lengths.split(",") if value.strip()]
    gt, _, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    counts, recovery, metric_frames, confidence_yield = _load_scored_frames(gt, want, deleaked=deleaked)

    written = _save_length_panels(metric_frames, counts, name, suffix)
    written.extend(save_recovery_and_confidence_yield_panels(recovery, confidence_yield, name, suffix))
    written.append(_save_top_locus_mirror(gt, name, suffix))
    written.append(
        save_legend_panel(
            [key for key in MODEL_ORDER if key in metric_frames],
            f"{name}_legend{suffix}",
            markers=True,
        )
    )
    for path in written:
        print(f"saved {path.stem}.{{pdf,png}} to {path.parent}")


if __name__ == "__main__":
    app()
