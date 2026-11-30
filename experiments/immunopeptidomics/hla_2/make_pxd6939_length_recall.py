"""Render PXD006939 HLA-II length metrics, backbone recovery and paired motifs.

Recall divides same-spectrum PTM-aware matches by reference PSMs; precision
divides by emissions, including invalid predictions. Bin both by reference
length and retain missing predictions as recall misses. Backdrop labels give
PSM counts.

Export separate unlettered panels and a shared legend. ``--deleaked`` selects the
MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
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
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    DBL_W,
    MODEL_ORDER,
    count_backdrop,
    draw_order,
    model_color,
    model_marker,
    models_for_benchmark,
    save_legend_panel,
    save_tile,
)
from experiments.immunopeptidomics.shared.search_recovery import (
    recovery_counts,
    save_recovery_panel,
)

LEN_ORDER = ["<=12", "13-15", "16-18", "19-21", ">=22"]
LEN_EDGES = [0, 12, 15, 18, 21, float("inf")]
# The two most populous bins reach the upper model lines, so their counts sit inside the bar base.
INSIDE_COUNT_LABEL_BINS = ("13-15", "16-18")


def panel_models() -> list[str]:
    """Return configured canonical model identities in the shared HLA display order."""
    return models_for_benchmark("hla2_pxd6939")


app = typer.Typer(add_completion=False, help=__doc__)


def _draw(ax: plt.Axes, frames: dict[str, pd.DataFrame], metric_col: str, title: str, counts: pd.Series) -> None:
    """Plot one metric against length bin, one line per model, over the bin-population backdrop."""
    count_backdrop(
        ax,
        counts.to_numpy(),
        label_rotation=90,
        inside_label_bins={counts.index.get_loc(length_bin) for length_bin in INSIDE_COUNT_LABEL_BINS},
    )
    xs = range(len(counts))
    # AlphaNovo paints last so it stays legible where the top models converge.
    for model_key in draw_order(frames):
        ax.plot(
            xs,
            frames[model_key].set_index("len_bin")[metric_col].reindex(counts.index),
            color=model_color(model_key),
            marker=model_marker(model_key),
            clip_on=False,
        )
    # Six ragged bin labels collide head-on at single-column width; rotation is cheaper than dropping labels.
    ax.set_xticks(list(xs), [str(v) for v in counts.index], rotation=45, ha="right")
    ax.set_title(title)
    ax.set_xlabel("peptide length (aa)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def _load_scored_frames(gt: str, keys: list[str]) -> tuple[pd.Series, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load saved PSM scores and summarize them by reference peptide length.

    Backbone recovery and length metrics use the same selected PSMs.
    """
    scored_by_model = novor.load_scored_frames("hla2_pxd6939", gt, keys)
    if not scored_by_model:
        raise ValueError("HLA-II length panels require at least one model")
    counts = None
    metric_frames = {}
    for key, spectra in scored_by_model.items():
        length_bins = pd.cut(spectra["nAA"], LEN_EDGES, labels=LEN_ORDER)
        summaries = [
            {"len_bin": length_bin, **novor.summarize(group)}
            for length_bin, group in spectra.groupby(length_bins, observed=True)
        ]
        metrics = pd.DataFrame(summaries)
        metrics["len_bin"] = pd.Categorical(metrics["len_bin"], categories=LEN_ORDER, ordered=True)
        metrics = metrics.sort_values("len_bin")
        model_counts = metrics.set_index("len_bin")["n_labeled"]
        assert int(model_counts.sum()) == len(spectra), "length bins must retain every reference PSM"
        if counts is None:
            counts = model_counts
        elif not model_counts.equals(counts):
            raise ValueError(f"HLA-II models do not share reference PSM length denominators: {key}")
        metric_frames[key] = metrics
    assert counts is not None
    recovery = recovery_counts(scored_by_model)
    logger.info(f"loaded current PTM-aware length metrics and peptide recovery for {len(recovery)} models")
    return counts, recovery, metric_frames


def _save_length_panels(frames: dict[str, pd.DataFrame], counts: pd.Series, name: str, suffix: str) -> list[Path]:
    written = []
    for panel, metric, title, ylabel in (
        ("recall", "peptide_recall", "PTM-aware peptide recall", "matched / reference PSMs"),
        ("precision", "peptide_precision", "PTM-aware peptide precision", "matched / emitted predictions"),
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
    inputs = benchmark.input_spectra("AlphaNovo", gt)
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
    keys = panel_models()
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
