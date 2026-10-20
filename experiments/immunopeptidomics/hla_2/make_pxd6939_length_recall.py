"""PXD006939 HLA-II de novo peptide recall and precision as a function of peptide length.

Class-II ligands are a ragged 9-25mer ladder and de novo models characteristically degrade on the long
peptides; a single overall number hides that. Recomputes same-spectrum PTM-aware matches from
the selected references and saved predictions, then draws recall and precision as standalone panels,
beside same-spectrum PTM-aware search recovery counts and the three best-powered alleles' motif mirrors.
Every panel and the shared model legend are written separately; panel letters are added during assembly.

Recall is ``PTM-aware matches / n_labeled`` (a skipped spectrum counts as a miss). Precision is
``PTM-aware matches / n_predicted``, using the shared metric summary and counting invalid emissions.
Both are binned on the ground-truth peptide length, so the two
panels share an x-axis and a denominator population. Models that predict on every spectrum have
``coverage == 1`` and therefore identical recall and precision; the panels separate only for models that
decline to predict (Casanovo's min-peaks filter, RNoVA's FDR gate). Pale bars behind both panels are the
labelled-spectrum population of each bin, so a swing on a thin bin cannot be mistaken for one that matters.

``--deleaked`` recomputes recall, precision, search recovery, and motifs on the strict
MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror import (
    _save_motif_atlas,
    top_allele_populations,
)
from experiments.immunopeptidomics.shared import novor, panel_style
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    shared_rawbases,
    variant,
)
from experiments.immunopeptidomics.shared.input_evidence import load_input_spectra
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    DBL_W,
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
    recovery_counts,
    save_recovery_panel,
)

LEN_ORDER = ["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]


def panel_models(*, deleaked: bool) -> list[str]:
    """Return models with scored evaluation tables for this variant in canonical order.

    Parameters
    ----------
    deleaked : bool
        Whether to select the train/test-deleaked ground truth.

    Returns
    -------
    list[str]
        Model keys with an ``eval_{model}_overall.csv`` table for the selected variant.
    """
    return models_with_eval("hla2_pxd6939", deleaked=deleaked)


app = typer.Typer(add_completion=False, help=__doc__)


def _draw(ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series) -> None:
    """Plot one metric against length bin, one line per model, over the bin-population backdrop."""
    count_backdrop(ax, counts.to_numpy())
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("len_bin")[metric_col].reindex(counts.index),
            color=model_color(model_key),
            marker=model_marker(model_key),
        )
    # Six ragged bin labels collide head-on at single-column width; rotation is cheaper than dropping labels.
    ax.set_xticks(list(xs), [str(v) for v in counts.index], rotation=45, ha="right")
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def _load_scored_frames(gt: str, keys: list[str]) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Recompute length metrics and backbone recovery from the same selected spectra."""
    scored_by_model = novor.load_scored_frames("hla2_pxd6939", gt, keys)
    if not scored_by_model:
        raise ValueError("HLA-II length panels require at least one model")
    counts = None
    metric_frames = {}
    for key, spectra in scored_by_model.items():
        length_bins = pd.cut(spectra["nAA"], [0, 12, 15, 18, 21, 25, float("inf")], labels=LEN_ORDER)
        summaries = [
            {"len_bin": length_bin, **novor.summarize(group)}
            for length_bin, group in spectra.groupby(length_bins, observed=True)
        ]
        metrics = pd.DataFrame(summaries)
        metrics["len_bin"] = pd.Categorical(metrics["len_bin"], categories=LEN_ORDER, ordered=True)
        metrics = metrics.sort_values("len_bin")
        model_counts = metrics.set_index("len_bin")["n_labeled"]
        assert int(model_counts.sum()) == len(spectra), "length bins must retain every labelled spectrum"
        if counts is None:
            counts = model_counts
        elif not model_counts.equals(counts):
            raise ValueError(f"HLA-II models do not share labelled-spectrum length denominators: {key}")
        metric_frames[key] = metrics
    assert counts is not None
    recovery = recovery_counts(scored_by_model)
    logger.info(f"loaded current PTM-aware length metrics and peptide recovery for {len(recovery)} models")
    return counts, recovery, metric_frames


def _save_length_panels(frames: dict[str, pd.DataFrame], counts: pd.Series, name: str, suffix: str) -> list[Path]:
    written = []
    for panel, metric, title, ylabel in (
        ("recall", "peptide_recall", "PTM-aware peptide recall", "matched / labelled spectra"),
        ("precision", "peptide_precision", "PTM-aware peptide precision", "matched / emitted spectra"),
    ):
        fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.82))
        _draw(ax, frames, metric, title, counts)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        written.append(save_tile(fig, f"{name}_{panel}{suffix}"))
        plt.close(fig)
    return written


def _save_top_mirrors(gt: str, name: str, suffix: str) -> Path:
    benchmark = BENCHMARKS["hla2_pxd6939"]
    runs = shared_rawbases(benchmark)
    inputs = load_input_spectra(benchmark.pred_dirs["alphanovo"], gt, benchmark.cohort_path)
    populations = top_allele_populations(gt, input_spectra=inputs, cohort_rawbases=runs)
    stem = f"{name}_motif_mirror_top{suffix}"
    _save_motif_atlas(populations, COL_W, panel_style.PANELS_DIR, stem)
    path = panel_style.PANELS_DIR / f"{stem}.png"
    assert path.is_file(), "the top-allele motifs must fit one bounded stack"
    return path


@app.command()
def main(
    name: str = typer.Option("pxd6939_hla2", "--name", help="Basename prefix; each panel appends its own."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-II length, recovery, and motif panels as standalone tiles."""
    apply_panel_style()
    gt, _, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    keys = panel_models(deleaked=deleaked)
    counts, recovery, metric_frames = _load_scored_frames(gt, keys)

    written = _save_length_panels(metric_frames, counts, name, suffix)
    written.append(save_recovery_panel(recovery, name, suffix))
    written.append(_save_top_mirrors(gt, name, suffix))
    legend_keys = [key for key in MODEL_ORDER if key in metric_frames]
    ncol = min(len(legend_keys), max(2, int(DBL_W // 0.85)))
    written.append(save_legend_panel(legend_keys, f"{name}_legend{suffix}", ncol=ncol, markers=True))
    for path in written:
        print(f"saved {path.stem}.{{pdf,png}} to {path.parent}")


if __name__ == "__main__":
    app()
