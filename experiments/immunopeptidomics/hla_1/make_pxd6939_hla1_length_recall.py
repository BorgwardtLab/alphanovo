"""PXD006939 HLA-I de novo peptide recall and precision as a function of peptide length.

The class-I analogue of ``hla_2/make_pxd6939_length_recall.py``. Class-I ligands occupy a narrow 8-11mer
window, so the class-II length bins (``<=12``/``13-15``/…) collapse every peptide into a single bucket and
the committed ``eval_{model}_per_length.csv`` tables are degenerate (one ``<=12`` row). This script
therefore recomputes the metrics per *exact* peptide length straight from the ground truth and each
model's predictions, rather than reading those tables.

Recall is ``PTM-aware matches / n_labeled`` (a skipped spectrum counts as a miss). Precision is
``PTM-aware matches / n_predicted``. Both are keyed on the ground-truth peptide length, so the panels share an x-axis
and a denominator population; they separate only for models that decline to predict on some spectra. Pale
bars behind both panels are the labelled-spectrum population of each length, so a swing on a thin bin
cannot be mistaken for a swing that matters.

A third panel counts reference backbones recovered by a PTM-aware match on their labelled spectra.
The motif tile compares the best-powered A, B, and C alleles on the same PSMs the search recovered --
see ``make_pxd6939_hla1_motif_mirror.py``. Every panel is written as its own file with a shared model
legend; panel letters are added during assembly.

Matching uses the shared Novor mass matcher, preserving reference and prediction PTM chemistry.
The frozen labelled cohort retains missing and invalid emissions in the recall denominator.

``--deleaked`` recomputes recall, precision, search recovery, and motifs on the strict
MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall --deleaked
"""

import json
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    shared_rawbases,
    variant,
)
from experiments.immunopeptidomics.shared.input_evidence import load_input_spectra
from experiments.immunopeptidomics.shared.logo import (
    draw_mirror_logo,
    set_mirror_population_title,
    shared_mirror_ylim,
)
from experiments.immunopeptidomics.shared.motifs import MirrorPopulation
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_ORDER,
    apply_panel_style,
    compact_facet_rows,
    count_backdrop,
    draw_order,
    model_color,
    model_marker,
    models_with_eval,
    save_legend_panel,
    save_tile,
)
from experiments.immunopeptidomics.shared.search_recovery import (
    recovery_counts,
    save_recovery_panel,
)

app = typer.Typer(add_completion=False, help=__doc__)
HLA1_LENGTH_RANGE = (8, 11)


def panel_models(*, deleaked: bool) -> list[str]:
    """Return models with scored evaluation tables for this variant in canonical order.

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
        Model key -> :func:`novor.per_length` table.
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
) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load only native length metrics and reference-backbone recovery for the shared cohort."""
    benchmark = BENCHMARKS["hla1_pxd6939"]
    shared_runs = shared_rawbases(benchmark)
    scored_by_model = novor.load_scored_frames("hla1_pxd6939", gt, panel_models(deleaked=deleaked))
    if not scored_by_model:
        raise ValueError("HLA-I length panels require at least one model")
    shared_labels = next(iter(scored_by_model.values()))
    metrics_by_model: dict[str, pd.DataFrame] = {}

    def scored_frames() -> Iterator[tuple[str, pd.DataFrame]]:
        for key, spectra in scored_by_model.items():
            metrics_by_model[key] = novor.per_length(spectra, lengths)
            logger.info(
                f"{key}: n_labeled={int(metrics_by_model[key]['n_labeled'].sum()):,} "
                f"recall={metrics_by_model[key]['recall'].mean():.4f}"
            )
            yield key, spectra[spectra["nAA"].between(*HLA1_LENGTH_RANGE)]

    recovery = recovery_counts(scored_frames())
    denominators = {int(frame["n_labeled"].sum()) for frame in metrics_by_model.values()}
    if len(denominators) != 1:
        raise ValueError(
            f"models do not share a denominator over {len(shared_runs)} shared runs: {sorted(denominators)}"
        )
    logger.info(
        f"populated {len(metrics_by_model)} models over {len(shared_runs)} shared runs from the "
        f"{'deleaked' if deleaked else 'full'} ground truth"
    )
    counts = shared_labels["nAA"].value_counts().reindex(lengths, fill_value=0)
    return counts, recovery, metrics_by_model


def _save_length_panels(frames: dict[str, pd.DataFrame], counts: pd.Series, name: str, suffix: str) -> list[Path]:
    written = []
    for metric, title, ylabel in (
        ("recall", "PTM-aware peptide recall", "matched / labelled spectra"),
        ("precision", "PTM-aware peptide precision", "matched / emitted spectra"),
    ):
        fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
        draw_length_metric(ax, frames, metric, title, counts)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        written.append(save_tile(fig, f"{name}_{metric}{suffix}"))
        plt.close(fig)
    return written


def _save_top_locus_mirror(gt: str, name: str, suffix: str) -> Path:
    benchmark = BENCHMARKS["hla1_pxd6939"]
    runs = shared_rawbases(benchmark)
    inputs = load_input_spectra(benchmark.pred_dirs["alphanovo"], gt, benchmark.cohort_path)
    lab, predictions, binders, genotypes = hla1_motifs.load_inputs(gt, cohort_rawbases=runs)
    available = sorted(set(binders["allele"]))
    populations = {}
    for locus in ("A", "B", "C"):
        candidates = [allele for allele in available if allele.startswith(f"{locus}*")]
        if not candidates:
            raise ValueError(f"no search binder membership for HLA-{locus}")
        allele = hla1_motifs.best_powered_allele(lab, binders, genotypes, candidates)
        populations[allele] = hla1_motifs.mirror_population(
            lab,
            predictions,
            binders,
            allele,
            genotypes,
            input_spectra=inputs,
        )
    return _save_top_locus_populations(populations, name, suffix)


def _save_top_locus_populations(populations: dict[str, MirrorPopulation], name: str, suffix: str) -> Path:
    """Export full-width locus facets with measured title and tick clearance."""
    assert len(populations) == 3, "top-locus motifs require one population per HLA-I locus"
    paired = [(p.paired_search, p.paired_prediction) for p in populations.values()]
    scale_pairs = paired if any(up for up, _ in paired) else [(p.search, p.prediction) for p in populations.values()]
    logo_ylim = shared_mirror_ylim(scale_pairs, isoleucine_as_leucine=True)
    height = len(populations) * hla1_motifs.FACET_HEIGHT_IN + hla1_motifs.FOOTER_IN
    fig, axes = plt.subplots(len(populations), 1, figsize=(COL_W, height), sharey=True, layout="constrained")
    compact_facet_rows(fig)
    for index, (allele, population) in enumerate(populations.items()):
        ax = axes[index]
        stats = draw_mirror_logo(
            ax,
            population.paired_search,
            population.paired_prediction,
            ylim=logo_ylim,
            tick_fs=plot_settings.axes["tick_size"],
            isoleucine_as_leucine=True,
            population_counts=population.counts,
        )
        set_mirror_population_title(ax, allele, stats["similarity"], population.counts)
        if index == 0:
            ax.set_ylabel("Bits")
        logger.info(
            f"{allele}: search={int(stats['n_up']):,} de novo={int(stats['n_down']):,} rho={stats['similarity']:.3f}"
        )
    fig.supxlabel(
        "peptide position · predictor-conditioned plausibility, not correctness",
        fontsize=plot_settings.axes["label_size"],
    )
    path = save_tile(fig, f"{name}_motif_mirror_top{suffix}")
    path.with_name(f"{path.stem}_populations.json").write_text(
        json.dumps({allele: p.counts for allele, p in populations.items()}, indent=2) + "\n"
    )
    plt.close(fig)
    return path


@app.command()
def main(
    lengths: str = typer.Option("8,9,10,11", "--lengths", help="Comma-separated exact peptide lengths."),
    name: str = typer.Option("pxd6939_hla1", "--name", help="Basename prefix; each panel appends its own."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-I length, reference-backbone recovery, and motif panels as standalone tiles."""
    apply_panel_style()
    want = [int(value) for value in lengths.split(",") if value.strip()]
    gt, _, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    counts, recovery, metric_frames = _load_scored_frames(gt, want, deleaked=deleaked)

    written = _save_length_panels(metric_frames, counts, name, suffix)
    written.append(save_recovery_panel(recovery, name, suffix))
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
