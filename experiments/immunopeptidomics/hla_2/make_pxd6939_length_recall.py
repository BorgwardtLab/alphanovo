"""PXD006939 HLA-II de novo peptide recall and precision as a function of peptide length.

Class-II ligands are a ragged 9-25mer ladder and de novo models characteristically degrade on the long
peptides; a single overall number hides that. Reads the per-length eval tables written by ``eval_model.py``
(``eval_{model}_per_length.csv``) and draws peptide-exact recall and peptide precision as standalone panels,
beside exact search-peptide recovery counts and the three best-powered alleles' motif mirrors. The final
panel plots two confidence-matched AlphaNovo yield curves over the shared 8--25mer universe: held-out search
peptides recovered exactly and production-FASTA candidates from unidentified spectra. Every curve
coordinate uses one score cutoff calibrated to a minimum exact precision on held-out search PSMs. Candidate
eligibility is vetoed against the complete search truth, then intersected with the audited FASTA additions
produced with anchor-bag, substring, exact-reference, and mass-equivalent filtering. Candidate precision is
not inferred. Every panel is written as its own file and the shared model legend as a sixth; panel letters
are added during assembly.

Recall is ``exact / n_labeled`` (a spectrum the model skipped counts as a miss). Precision is
``exact / n_predicted``, recovered from the same table as ``peptide_exact_recall / coverage`` since
``coverage = n_predicted / n_labeled``. Both are binned on the ground-truth peptide length, so the two
panels share an x-axis and a denominator population. Models that predict on every spectrum have
``coverage == 1`` and therefore identical recall and precision; the panels separate only for models that
decline to predict (CasaNovo's min-peaks filter, RNovA's FDR gate). Pale bars behind both panels are the
labelled-spectrum population of each bin, so a swing on a thin bin cannot be mistaken for one that matters.

``--deleaked`` recomputes recall, precision, search recovery, motifs, and score calibration on the strict
MetaPTCM v0.8.3 construction-time holdout. The complete search truth still vetoes candidate scans and
peptides so a held-out identification cannot be relabelled as beyond-search.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
"""

from collections.abc import Iterator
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
    top_allele_mirrors,
)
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
    confidence_yield_curve,
    load_fasta_additions,
    recovery_counts,
    save_recovery_and_confidence_yield_panels,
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
    """Per-length eval table for one model, with peptide precision derived from recall and coverage.

    Parameters
    ----------
    model_key : str
        Model key, e.g. ``"alphanovo"``.
    eval_dir : str
        Directory holding the ``eval_{model}_per_length.csv`` tables of the selected variant.

    Returns
    -------
    pd.DataFrame | None
        Table ordered by length bin with an added ``peptide_precision`` column, or ``None`` when the
        model has no eval table on disk.
    """
    path = f"{eval_dir}/eval_{model_key}_per_length.csv"
    try:
        d = pd.read_csv(path)
    except FileNotFoundError:
        return None
    d["peptide_precision"] = d["peptide_exact_recall"] / d["coverage"]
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


def _load_scored_frames(gt: str, keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    benchmark = BENCHMARKS["hla2_pxd6939"]
    shared_runs = shared_rawbases(benchmark)
    calibration_labels = ds.load_labels(gt)
    shared_labels = calibration_labels[calibration_labels["rawbase"].isin(shared_runs)]
    alphanovo_predictions: pd.DataFrame | None = None

    def scored_frames(labelled: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
        nonlocal alphanovo_predictions
        for key in keys:
            predictions = ds.load_top_beam(benchmark.pred_dirs[key])
            if key == "alphanovo":
                alphanovo_predictions = predictions
            yield key, ds.scored_spectra(predictions, labelled, shared_runs)

    recovery = recovery_counts(scored_frames(shared_labels))
    if alphanovo_predictions is None:
        raise ValueError("AlphaNovo predictions are required for confidence-matched yield")
    full_search_labels = calibration_labels if gt == benchmark.gt else ds.load_labels(benchmark.gt)
    calibration_runs = set(alphanovo_predictions["rawbase"])
    calibration = ds.scored_spectra(alphanovo_predictions, calibration_labels, calibration_runs)
    additions = load_fasta_additions(PXD006939_PER_RUN_FASTA_ROOT, "hla2")
    confidence_yield = confidence_yield_curve(
        calibration,
        full_search_labels,
        alphanovo_predictions,
        additions,
    )
    logger.info(f"loaded exact peptide recovery for {len(recovery)} models over {len(shared_runs)} shared runs")
    return recovery, confidence_yield


def _save_length_panels(frames: dict[str, pd.DataFrame], counts: pd.Series, name: str, suffix: str) -> list[Path]:
    written = []
    for panel, metric, title, ylabel in (
        ("recall", "peptide_exact_recall", "Peptide exact recall", "exact / labelled spectra"),
        ("precision", "peptide_precision", "Peptide precision", "exact / predicted spectra"),
    ):
        fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.82))
        _draw(ax, frames, metric, title, counts)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        written.append(save_tile(fig, f"{name}_{panel}{suffix}"))
        plt.close(fig)
    return written


def _save_top_mirrors(gt: str, name: str, suffix: str) -> Path:
    mirrors = top_allele_mirrors(gt)
    logo_ylim = shared_mirror_ylim(mirrors.values())
    fig, axes = plt.subplots(
        1,
        len(mirrors),
        figsize=(COL_W, COL_W * 0.48),
        sharey=True,
        squeeze=False,
    )
    for index, (allele, (up, down)) in enumerate(mirrors.items()):
        ax = axes[0, index]
        stats = draw_mirror_logo(
            ax,
            up,
            down,
            open_groove=True,
            core_start=FLANK_RESIDUES,
            position_labels=MOTIF_POSITION_LABELS,
            context_x=CONTEXT_LABEL_X_BY_ALLELE.get(allele),
            context_alignment=CONTEXT_LABEL_ALIGNMENT_BY_ALLELE.get(allele, "center"),
            ylim=logo_ylim,
            tick_fs=plot_settings.axes["tick_size"],
        )
        ax.set_title(
            f"{allele}  $\\rho$={stats['similarity']:.2f}",
            fontsize=plot_settings.axes["label_size"],
            pad=2,
        )
        if index == 0:
            ax.set_ylabel("Bits")
    fig.supxlabel(
        "Flank -3…-1 · predicted 9-mer binding core 1…9 · flank +1…+3",
        fontsize=plot_settings.axes["label_size"],
    )
    fig.tight_layout()
    path = save_tile(fig, f"{name}_motif_mirror_top{suffix}")
    plt.close(fig)
    return path


@app.command()
def main(
    name: str = typer.Option("pxd6939_hla2", "--name", help="Basename prefix; each panel appends its own."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the HLA-II length, recovery, motif, and confidence-yield panels as standalone tiles."""
    apply_panel_style()
    gt, eval_dir, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    keys = panel_models(deleaked=deleaked)
    metric_frames = {key: frame for key in keys if (frame := _load(key, eval_dir)) is not None}
    if not metric_frames:
        raise FileNotFoundError(f"no eval_*_per_length.csv under {eval_dir}")
    counts = pd.concat(metric_frames.values()).groupby("len_bin", observed=True)["n_labeled"].max()
    recovery, confidence_yield = _load_scored_frames(gt, list(metric_frames))

    written = _save_length_panels(metric_frames, counts, name, suffix)
    written.extend(save_recovery_and_confidence_yield_panels(recovery, confidence_yield, name, suffix))
    written.append(_save_top_mirrors(gt, name, suffix))
    legend_keys = [key for key in MODEL_ORDER if key in metric_frames]
    ncol = min(len(legend_keys), max(2, int(DBL_W // 0.85)))
    written.append(save_legend_panel(legend_keys, f"{name}_legend{suffix}", ncol=ncol, markers=True))
    for path in written:
        print(f"saved {path.stem}.{{pdf,png}} to {path.parent}")


if __name__ == "__main__":
    app()
