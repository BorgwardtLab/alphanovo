"""PXD006939 HLA-II de novo peptide recall and precision as a function of peptide length.

Class-II ligands are a ragged 9-25mer ladder and de novo models characteristically degrade on the long
peptides; a single overall number hides that. Reads the per-length eval tables written by ``eval_model.py``
(``eval_{model}_per_length.csv``) and draws PTM-aware peptide recall and precision as standalone panels,
beside same-spectrum PTM-aware search recovery counts and the three best-powered alleles' motif mirrors.
Every panel and the shared model legend are written separately; panel letters are added during assembly.

Recall is ``PTM-aware matches / n_labeled`` (a skipped spectrum counts as a miss). Precision is
``PTM-aware matches / n_predicted``, using the shared metric summary and counting invalid emissions.
Both are binned on the ground-truth peptide length, so the two
panels share an x-axis and a denominator population. Models that predict on every spectrum have
``coverage == 1`` and therefore identical recall and precision; the panels separate only for models that
decline to predict (CasaNovo's min-peaks filter, RNovA's FDR gate). Pale bars behind both panels are the
labelled-spectrum population of each bin, so a swing on a thin bin cannot be mistaken for one that matters.

``--deleaked`` recomputes recall, precision, search recovery, and motifs on the strict
MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror import (
    CONTEXT_LABEL_ALIGNMENT_BY_ALLELE,
    CONTEXT_LABEL_X_BY_ALLELE,
    FLANK_RESIDUES,
    MOTIF_POSITION_LABELS,
    top_allele_populations,
)
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared.deleak import (
    BENCHMARKS,
    shared_rawbases,
    variant,
)
from experiments.immunopeptidomics.shared.input_evidence import load_input_spectra
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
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
    """Model keys scored on this benchmark variant, in panel order.

    Discovered rather than enumerated: a hard-coded list is what kept the baselines added later out of
    these panels long after their eval tables had been written.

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


def _load(model_key: str, eval_dir: str) -> pd.DataFrame | None:
    """Load a PTM-aware per-length eval table, rejecting obsolete endpoints.

    Parameters
    ----------
    model_key : str
        Model key, e.g. ``"alphanovo"``.
    eval_dir : str
        Directory holding the ``eval_{model}_per_length.csv`` tables of the selected variant.

    Returns
    -------
    pd.DataFrame | None
        Table ordered by length bin, or ``None`` when the model has no eval table on disk.
    """
    path = f"{eval_dir}/eval_{model_key}_per_length.csv"
    try:
        d = pd.read_csv(path)
    except FileNotFoundError:
        return None
    if "metric_endpoint" not in d or not d["metric_endpoint"].eq("ptm_aware_novor").all():
        raise ValueError(f"{path}: expected PTM-aware Novor metrics; regenerate evaluation")
    d["len_bin"] = pd.Categorical(d["len_bin"], categories=LEN_ORDER, ordered=True)
    return d.sort_values("len_bin")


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


def _load_scored_frames(gt: str, keys: list[str]) -> pd.DataFrame:
    """Load PTM-aware reference-backbone recovery for the frozen cohort."""
    recovery = recovery_counts(novor.load_scored_frames("hla2_pxd6939", gt, keys))
    logger.info(f"loaded PTM-aware peptide recovery for {len(recovery)} models")
    return recovery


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
    paired = [(p.paired_search, p.paired_prediction) for p in populations.values()]
    scale_pairs = paired if any(up for up, _ in paired) else [(p.search, p.prediction) for p in populations.values()]
    logo_ylim = shared_mirror_ylim(scale_pairs, isoleucine_as_leucine=True)
    fig, axes = plt.subplots(
        1,
        len(populations),
        figsize=(COL_W, COL_W * 0.48),
        sharey=True,
        squeeze=False,
    )
    for index, (allele, population) in enumerate(populations.items()):
        ax = axes[0, index]
        stats = draw_mirror_logo(
            ax,
            population.paired_search,
            population.paired_prediction,
            open_groove=True,
            core_start=FLANK_RESIDUES,
            position_labels=MOTIF_POSITION_LABELS,
            context_x=CONTEXT_LABEL_X_BY_ALLELE.get(allele),
            context_alignment=CONTEXT_LABEL_ALIGNMENT_BY_ALLELE.get(allele, "center"),
            ylim=logo_ylim,
            tick_fs=plot_settings.axes["tick_size"],
            isoleucine_as_leucine=True,
            population_counts=population.counts,
        )
        ax.set_title(
            f"{allele}  paired $\\rho$={stats['similarity']:.2f}",
            fontsize=plot_settings.axes["label_size"],
            pad=2,
        )
        if index == 0:
            ax.set_ylabel("Bits")
    fig.supxlabel(
        "Flanks ±3 · predicted core 1-9\nPredictor-conditioned plausibility, not correctness",
        fontsize=plot_settings.axes["label_size"],
    )
    fig.tight_layout()
    path = save_tile(fig, f"{name}_motif_mirror_top{suffix}")
    path.with_name(f"{path.stem}_populations.json").write_text(
        json.dumps({allele: p.counts for allele, p in populations.items()}, indent=2) + "\n"
    )
    plt.close(fig)
    return path


@app.command()
def main(
    name: str = typer.Option("pxd6939_hla2", "--name", help="Basename prefix; each panel appends its own."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-II length, recovery, and motif panels as standalone tiles."""
    apply_panel_style()
    gt, eval_dir, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    keys = panel_models(deleaked=deleaked)
    metric_frames = {key: frame for key in keys if (frame := _load(key, eval_dir)) is not None}
    if not metric_frames:
        raise FileNotFoundError(f"no eval_*_per_length.csv under {eval_dir}")
    counts = pd.concat(metric_frames.values()).groupby("len_bin", observed=True)["n_labeled"].max()
    recovery = _load_scored_frames(gt, list(metric_frames))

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
