"""Redraw the panels of Figures HL1 and HL2 in the project figure style.

The panels started life in Illustrator (``Figure HL1.ai``, ``Figure HL2.ai``). This
module regenerates them from the deposited source data through
:mod:`alphanovo.utils.figures`, so fonts, line weights and colors follow the
manuscript artwork rules in
:data:`~alphanovo.utils.figures.defaults.plot_settings`.

Each panel gets its own PDF at the physical size listed in :data:`PANEL_SIZES_MM`,
ready to place at 100 % in Illustrator. Scaling a placed PDF scales its baked-in text
too, and that is how labels leave the 5-7 pt window. Panel letters stay off the panels
so they can live on a dedicated Illustrator layer. Each PDF gets a PNG proof beside it.

Panels are no larger than the text needs. Ticks are short, label padding is minimal,
and tick labels stay horizontal wherever they fit, so the composited figure spends its
area on data instead of margins. Legends attach to the figure with an ``outside``
location, which makes constrained layout reserve room for them inside the declared
panel size instead of dropping them on the data.

Three panels of Figure HL2 are missing rather than faked: ``a`` (a biological
schematic plus a FACS density plot), ``b`` and ``f`` (flow-cytometry histograms). All
three need per-event cytometry data, and the workbook carries peptide-level tables
only.

Usage
-----
``uv run python -m experiments.dark_immunopeptidome.panels``

Reads the workbook from and writes the panels to
``/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome``.
Override with ``--source-data`` and ``--output-dir``.

See ``experiments/dark_immunopeptidome/README.md`` for the layout of the share and
the gaps in the reproduction.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.legend import Legend

from alphanovo.utils.figures.colors import BaseColors
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, label_axes, save_figure
from experiments.dark_immunopeptidome import data
from experiments.dark_immunopeptidome.logo import draw_logo, information_matrix

# Final printed size of every panel, width x height in mm: the smallest box that
# still holds its labels at 5-7 pt. Heights are shared within a row so the panels
# align when placed at 100 %, and each row fits a 183 mm double column with 3 mm
# gutters (36+24+32+28+48 = 168, 42+50+64 = 156, 52+40 = 92, 42+46+50 = 138).
# Resize here, never by scaling in Illustrator.
PANEL_SIZES_MM = {
    "hl1_a": (36.0, 38.0),
    "hl1_b": (24.0, 38.0),
    "hl1_c": (32.0, 38.0),
    "hl1_d": (28.0, 38.0),
    "hl1_e": (48.0, 38.0),
    "hl1_f": (42.0, 54.0),
    "hl1_g": (50.0, 54.0),
    "hl1_h": (64.0, 54.0),
    "hl2_c": (52.0, 40.0),
    "hl2_d": (40.0, 40.0),
    "hl2_e_9mer": (42.0, 34.0),
    "hl2_e_10mer": (46.0, 34.0),
    "hl2_e_11mer": (50.0, 34.0),
}

UNTREATED_COLOR = BaseColors.get("grey")
IFNG_COLOR = BaseColors.get("red")
DARK_COLOR = BaseColors.get("red")
CANONICAL_COLOR = BaseColors.get("grey")
POINT_COLOR = BaseColors.get("grey", lighten=-0.35)
REFERENCE_LINE_COLOR = BaseColors.get("black", alpha=0.55)

ORF_CLASS_COLORS = {
    "Canonical": BaseColors.get("grey"),
    "uORF": BaseColors.get("red"),
    "intORF": BaseColors.get("orange"),
    "dORF": BaseColors.get("blue"),
    "ncRNA": BaseColors.get("green"),
    "Amino acid flip": BaseColors.get("lightblue"),
    "Others": BaseColors.get("grey", lighten=0.4),
}

PATHWAY_COLORS = {
    "Constitutive proteasome": BaseColors.get("lightblue"),
    "Immunoproteasome": BaseColors.get("orange"),
    "Antigen processing": BaseColors.get("red"),
}

RESIDUE_CLASS_COLORS = {
    "acidic": BaseColors.get("lightred"),
    "polar uncharged": BaseColors.get("lightgreen"),
    "special": BaseColors.get("lightorange"),
    "nonpolar": BaseColors.get("grey"),
    "hydrophobic": BaseColors.get("grey", lighten=-0.45),
    "basic": BaseColors.get("lightblue"),
}

IFNG = r"IFN$\gamma$"
LOG2_RESPONSE = r"log$_2$ " + IFNG + "/Untreated"
WEIGHTED_LOG2FC = r"log$_2$FC, weighted"

# Bubble areas in HL1h span 22 to 426 dark immunopeptides; a linear area map turns
# everything below ~50 into a dot. Areas are log-scaled instead, matching the
# 1/10/100 size legend of the original panel.
_BUBBLE_INTERCEPT_PT2 = 3.0
_BUBBLE_DECADE_PT2 = 9.0
_BUBBLE_LEGEND_COUNTS = (1, 10, 100)

# Whiskers on HL1f cover the 5th-95th percentiles. Transcript levels run over eight
# orders of magnitude, so Tukey's 1.5*IQR fence lands below zero and the default
# whisker degenerates to the sample minimum.
_BOXPLOT_WHISKERS = (5, 95)

# Constrained-layout margin, in inches. The default 3 pt border is ~1 mm of white
# on every edge of a 30 mm panel; Illustrator supplies the inter-panel gutter.
LAYOUT_PAD_IN = 0.01

_TICK_STYLE = {"length": 1.8, "pad": 1.2, "width": plot_settings.linewidths["small"]}
_LABEL_PAD_PT = 1.5

_LEGEND_STYLE = {
    "frameon": False,
    "handlelength": 0.7,
    "handletextpad": 0.35,
    "borderpad": 0.0,
    "labelspacing": 0.2,
    "borderaxespad": 0.1,
}


def _bubble_area(counts: np.ndarray | float) -> np.ndarray | float:
    """Marker area in pt^2 for a dark-immunopeptide count."""
    return _BUBBLE_INTERCEPT_PT2 + _BUBBLE_DECADE_PT2 * np.log10(counts)


def _swatches(mapping: dict[str, tuple[float, ...]], marker: str = "s") -> list[plt.Line2D]:
    """Legend handles for a label-to-color mapping."""
    return [
        plt.Line2D([], [], marker=marker, linestyle="none", markersize=2.2, color=color, label=label)
        for label, color in mapping.items()
    ]


def _outside_legend(ax: plt.Axes, handles: list[plt.Line2D], loc: str, **kwargs) -> Legend:
    """Attach a legend outside ``ax``, in space reserved by constrained layout."""
    figure = ax.get_figure()
    assert figure is not None
    return figure.legend(handles=handles, loc=loc, **_LEGEND_STYLE, **kwargs)


def _grid(ax: plt.Axes, axis: str) -> None:
    """Restrict the styled grid to one axis and push it behind the data."""
    ax.grid(visible=False)
    ax.grid(visible=True, axis=axis, linewidth=plot_settings.linewidths["small"], alpha=0.4)  # ty: ignore
    ax.set_axisbelow(True)


def _thousands(ax: plt.Axes, axis: str = "y") -> None:
    """Format an axis with thousands separators, as in the original panels."""
    getattr(ax, f"{axis}axis").set_major_formatter(lambda value, _pos: f"{value:,.0f}")


def _significance_stars(pvalue: float) -> str:
    """Conventional star notation for a p-value."""
    for threshold, stars in ((1e-3, "***"), (1e-2, "**"), (5e-2, "*")):
        if pvalue < threshold:
            return stars
    return "n.s."


def panel_hl1a(ax: plt.Axes, counts: pd.DataFrame) -> None:
    """Identified peptides per cell line, with and without IFN-gamma."""
    positions = np.arange(len(counts))
    width = 0.38
    ax.bar(positions - width / 2, counts["untreated"], width, color=UNTREATED_COLOR)
    ax.bar(positions + width / 2, counts["ifng"], width, color=IFNG_COLOR)
    ax.set_xticks(positions)
    ax.set_xticklabels(counts["cell_line"], rotation=90, fontsize=plot_settings.font_sizes["small"])
    ax.set_xlim(-0.6, len(counts) - 0.4)
    ax.set_ylim(0, counts["ifng"].max() * 1.05)
    _thousands(ax)
    _grid(ax, "y")
    label_axes(ax, xlabel="Peripheral nerve sheath", ylabel="# Peptides")
    _outside_legend(
        ax,
        _swatches({"Untreated": UNTREATED_COLOR, IFNG: IFNG_COLOR}),
        "outside upper center",
        ncol=2,
        columnspacing=1.0,
    )


def panel_hl1b(ax: plt.Axes, counts: pd.DataFrame, pvalue: float) -> None:
    """Per-cell-line change in peptide count on IFN-gamma treatment."""
    for _, row in counts.iterrows():
        ax.plot([0, 1], [row["untreated"], row["ifng"]], color=POINT_COLOR, linewidth=0.5, zorder=1)
    ax.scatter(np.zeros(len(counts)), counts["untreated"], s=5, color=UNTREATED_COLOR, edgecolor="none", zorder=2)
    ax.scatter(np.ones(len(counts)), counts["ifng"], s=5, color=IFNG_COLOR, edgecolor="none", zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Untreated", IFNG])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, counts["ifng"].max() * 1.1)
    _thousands(ax)
    _grid(ax, "y")
    label_axes(ax, ylabel="# Peptides", title=f"$p$ = {pvalue:.4f}")


def panel_hl1c(ax: plt.Axes, lengths: pd.DataFrame) -> None:
    """Length distribution of the class I HLA-bound peptides."""
    ax.bar(lengths["length"], lengths["count"], width=0.7, color=CANONICAL_COLOR)
    ax.set_xticks(lengths["length"])
    _thousands(ax)
    _grid(ax, "y")
    label_axes(ax, xlabel="Peptide length (a.a.)", ylabel="# Peptides")


def panel_hl1d(ax: plt.Axes, fractions: pd.DataFrame) -> None:
    """Canonical versus dark share of the immunopeptidome per cell line."""
    positions = np.arange(len(fractions))
    dark = fractions["dark"] * 100
    ax.bar(positions, dark, width=0.65, color=DARK_COLOR)
    ax.bar(positions, fractions["canonical"] * 100, width=0.65, bottom=dark, color=CANONICAL_COLOR)
    ax.set_xticks(positions)
    ax.set_xticklabels(fractions["cell_line"], rotation=90, fontsize=plot_settings.font_sizes["small"])
    ax.set_xlim(-0.6, len(fractions) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    _grid(ax, "y")
    label_axes(ax, ylabel="% Peptides")
    _outside_legend(
        ax,
        _swatches({"Canonical": CANONICAL_COLOR, "Dark": DARK_COLOR}),
        "outside upper center",
        ncol=2,
        columnspacing=1.0,
    )


def panel_hl1e(ax: plt.Axes, classes: pd.DataFrame) -> None:
    """Source-ORF composition of the class I HLA-bound peptides."""
    total = int(classes["count"].sum())
    ax.pie(
        classes["count"],
        colors=[ORF_CLASS_COLORS[name] for name in classes["orf_class"]],
        startangle=90,
        counterclock=False,
        wedgeprops={"linewidth": plot_settings.linewidths["small"], "edgecolor": "white"},
    )
    ax.grid(visible=False)
    swatches = {
        f"{name} ({count:,})": ORF_CLASS_COLORS[name]
        for name, count in zip(classes["orf_class"], classes["count"], strict=True)
    }
    # Below rather than beside: an outside-right legend squeezes the axes so far
    # that the centred title overruns the panel.
    _outside_legend(ax, _swatches(swatches), "outside lower center", ncol=2, columnspacing=0.6)
    label_axes(ax, title=f"Class I HLA-bound peptides ($n$ = {total:,})")


def panel_hl1f(ax: plt.Axes, levels: dict[str, np.ndarray], pvalues: dict[str, float]) -> None:
    """Transcript levels of the genes contributing to the immunopeptidome."""
    groups = list(levels)
    ax.boxplot(
        [levels[group] for group in groups],
        positions=np.arange(len(groups)),
        widths=0.5,
        whis=_BOXPLOT_WHISKERS,
        showfliers=False,
        medianprops={"color": IFNG_COLOR, "linewidth": plot_settings.linewidths["large"]},
        boxprops={"linewidth": plot_settings.linewidths["medium"]},
        whiskerprops={"linewidth": plot_settings.linewidths["medium"]},
        capprops={"linewidth": plot_settings.linewidths["medium"]},
    )
    ax.set_yscale("log")
    # Decimal decade labels, not 10^n: mathtext renders the exponent at 0.7x the
    # base size, which drops it under Nature's 5 pt floor.
    ax.yaxis.set_major_formatter(lambda value, _pos: f"{value:,.10g}")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(
        [group.replace(" ", "\n") for group in groups], fontsize=plot_settings.font_sizes["small"], linespacing=0.9
    )
    _grid(ax, "y")
    label_axes(ax, ylabel="Transcript level (TPM)")
    ceiling = max(float(np.percentile(values, _BOXPLOT_WHISKERS[1])) for values in levels.values())
    ax.set_ylim(top=ceiling * 8)
    for position, group in enumerate(groups):
        if group in pvalues:
            ax.text(
                position,
                ceiling * 1.5,
                _significance_stars(pvalues[group]),
                ha="center",
                va="bottom",
                fontsize=plot_settings.font_sizes["medium"],
            )


def panel_hl1g(ax: plt.Axes, response: pd.DataFrame) -> None:
    """IFN-gamma response of the antigen-presentation machinery.

    The study did not quantify ERAP2 and CD74 in NF90-8. Those cell lines contribute
    no dot, and the bar shows the mean of the remaining lines.
    """
    positions = np.arange(len(response))[::-1]
    ax.barh(
        positions,
        response["mean_log2fc"],
        height=0.7,
        color=[PATHWAY_COLORS[group] for group in response["group"]],
    )
    per_line = response[list(data.CELL_LINES)].to_numpy(dtype=float)
    for column in per_line.T:
        ax.scatter(column, positions, s=2.0, color=POINT_COLOR, edgecolor="none", zorder=3)
    ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["medium"])
    ax.set_yticks(positions)
    ax.set_yticklabels(response["gene"], fontsize=plot_settings.font_sizes["small"])
    ax.set_ylim(-0.7, len(response) - 0.3)
    ax.set_xlim(np.nanmin(per_line) * 1.1, np.nanmax(per_line) * 1.05)
    _grid(ax, "x")
    label_axes(ax, xlabel=LOG2_RESPONSE)
    _outside_legend(ax, _swatches(PATHWAY_COLORS), "outside lower center")


def panel_hl1h(ax: plt.Axes, enrichment: pd.DataFrame, correlation: tuple[float, float]) -> None:
    """Canonical versus dark IFN-gamma response, by C-terminal residue."""
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.scatter(
        enrichment["canonical"],
        enrichment["dark"],
        s=_bubble_area(enrichment["n_dark"].to_numpy(dtype=float)),
        color=[RESIDUE_CLASS_COLORS[name] for name in enrichment["residue_class"]],
        edgecolor="white",
        linewidth=plot_settings.linewidths["small"],
        zorder=2,
    )
    for residue, x, y in zip(enrichment["residue"], enrichment["canonical"], enrichment["dark"], strict=True):
        ax.annotate(
            str(residue),
            (float(x), float(y)),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=plot_settings.font_sizes["small"],
        )
    _grid(ax, "both")
    rho, pvalue = correlation
    label_axes(
        ax,
        xlabel=LOG2_RESPONSE + "\n(canonical immunopeptidome)",
        ylabel=LOG2_RESPONSE + "\n(dark immunopeptidome)",
        title=rf"Spearman's $\rho$ = {rho:.3f} ($p$ = {pvalue:.4f})",
    )
    size_handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=float(np.sqrt(_bubble_area(float(count)))),
            color=BaseColors.get("grey", lighten=-0.2),
            label=f"{count}",
        )
        for count in _BUBBLE_LEGEND_COUNTS
    ]
    _outside_legend(ax, size_handles, "outside right upper", title="# Peptides")
    class_labels = {name.capitalize(): color for name, color in RESIDUE_CLASS_COLORS.items()}
    _outside_legend(ax, _swatches(class_labels, marker="o"), "outside lower center", ncol=3, columnspacing=0.8)


def panel_hl2c(ax: plt.Axes, screen: pd.DataFrame) -> None:
    """Weighted fold change of every library peptide, ranked."""
    ranked = screen.sort_values("rank")
    binder = ranked["is_binder"].to_numpy()
    for mask, color, size in ((~binder, CANONICAL_COLOR, 0.5), (binder, DARK_COLOR, 1.0)):
        ax.scatter(ranked.loc[mask, "rank"], ranked.loc[mask, "weighted_log2fc"], s=size, color=color, linewidths=0)
    n_binders = int(binder.sum())
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.axvline(n_binders, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.set_xlim(0, len(screen))
    ax.set_xticks([1, len(screen)])
    _thousands(ax, "x")
    _grid(ax, "y")
    label_axes(ax, xlabel="Peptides", ylabel=WEIGHTED_LOG2FC, title=f"Binders ($n$ = {n_binders})")
    ax.title.set_color(DARK_COLOR)


def panel_hl2d(ax: plt.Axes, screen: pd.DataFrame) -> None:
    """Replicate agreement of the weighted fold changes."""
    binder = screen["is_binder"].to_numpy()
    for mask, color, size in ((~binder, CANONICAL_COLOR, 0.5), (binder, DARK_COLOR, 1.4)):
        ax.scatter(screen.loc[mask, "replicate_1"], screen.loc[mask, "replicate_2"], s=size, color=color, linewidths=0)
    limit = float(np.abs(screen[["replicate_1", "replicate_2"]].to_numpy()).max()) * 1.05
    ax.axhline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.axvline(0, color=REFERENCE_LINE_COLOR, linewidth=plot_settings.linewidths["small"], linestyle="--")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    _grid(ax, "both")
    label_axes(ax, xlabel=WEIGHTED_LOG2FC + ", replicate 1", ylabel=WEIGHTED_LOG2FC + ", replicate 2")


def panel_hl2e(ax: plt.Axes, peptides: list[str], ceiling: float, *, length: int, allele: str = "HLA-A*02:01") -> None:
    """Binder motif for one peptide length, as a Shannon information logo.

    ``ceiling`` is shared across the three length panels so their bit scales stay
    comparable once composited.
    """
    draw_logo(ax, information_matrix(peptides))
    ax.set_ylim(0, ceiling * 1.05)
    ax.set_xticks(range(1, length + 1))
    ax.tick_params(axis="x", labelsize=plot_settings.font_sizes["small"])
    ax.grid(visible=False)
    label_axes(ax, xlabel="Position", ylabel="Bits", title=f"{allele}, {len(peptides)} peptides ({length}-mer)")


def panel_renderers(source: data.SourceData) -> dict[str, Callable[[plt.Axes], None]]:
    """Bind every panel to its source data.

    Parameters
    ----------
    source : data.SourceData
        Open source-data workbook.

    Returns
    -------
    dict of str to callable
        Panel name (matching a key of :data:`PANEL_SIZES_MM`) to a function that
        draws that panel on a given axes.
    """
    counts = data.peptide_counts(source)
    pvalue = data.ifng_response_pvalue(counts)
    levels = data.transcript_levels(source)
    enrichment = data.c_terminal_enrichment(source)
    screen = data.library_screen(source)
    motifs = data.binder_motifs(screen)
    ceiling = max(float(information_matrix(peptides).sum(axis=1).max()) for peptides in motifs.values())

    renderers: dict[str, Callable[[plt.Axes], None]] = {
        "hl1_a": lambda ax: panel_hl1a(ax, counts),
        "hl1_b": lambda ax: panel_hl1b(ax, counts, pvalue),
        "hl1_c": lambda ax: panel_hl1c(ax, data.peptide_lengths(source)),
        "hl1_d": lambda ax: panel_hl1d(ax, data.dark_fraction(source)),
        "hl1_e": lambda ax: panel_hl1e(ax, data.orf_classes(source)),
        "hl1_f": lambda ax: panel_hl1f(ax, levels, data.transcript_level_pvalues(levels)),
        "hl1_g": lambda ax: panel_hl1g(ax, data.antigen_presentation_response(source)),
        "hl1_h": lambda ax: panel_hl1h(ax, enrichment, data.c_terminal_correlation(enrichment)),
        "hl2_c": lambda ax: panel_hl2c(ax, screen),
        "hl2_d": lambda ax: panel_hl2d(ax, screen),
    }
    for length, peptides in motifs.items():
        renderers[f"hl2_e_{length}mer"] = lambda ax, peptides=peptides, length=length: panel_hl2e(
            ax, peptides, ceiling, length=length
        )
    return renderers


def style_panel_axes(ax: plt.Axes) -> None:
    """Apply the family's per-axes treatment: open spines, short ticks, tight label pads.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to style in place.
    """
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="both", which="both", **_TICK_STYLE)
    ax.xaxis.labelpad = _LABEL_PAD_PT
    ax.yaxis.labelpad = _LABEL_PAD_PT


def draw_panel_on(ax: plt.Axes, draw: Callable[[plt.Axes], None]) -> None:
    """Style an axes, draw one panel on it, then settle the title.

    The single place the family's per-axes treatment is applied, so a panel looks
    the same whether it is rendered on its own canvas by :func:`render_panel` or
    into a shared sheet by :mod:`experiments.dark_immunopeptidome.composite`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    draw : callable
        Function that draws the panel on an axes.
    """
    style_panel_axes(ax)
    draw(ax)
    ax.title.set_size(plot_settings.axes["title_size"])
    ax.title.set_position((0.5, 1.0))


def render_panel(name: str, draw: Callable[[plt.Axes], None]) -> plt.Figure:
    """Draw one panel on its own canvas at the size declared in :data:`PANEL_SIZES_MM`.

    Parameters
    ----------
    name : str
        Panel name, a key of :data:`PANEL_SIZES_MM`.
    draw : callable
        Function that draws the panel on an axes.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered panel.

    Raises
    ------
    KeyError
        If ``name`` has no declared size.
    """
    width_mm, height_mm = PANEL_SIZES_MM[name]
    fig, axm = create_figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.get_layout_engine().set(w_pad=LAYOUT_PAD_IN, h_pad=LAYOUT_PAD_IN)
    draw_panel_on(axm.next(), draw)
    return fig


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    source_data: Path = typer.Option(
        data.SOURCE_DATA_PATH, "--source-data", help="Path to the published Source Data workbook (.xlsx)."
    ),
    output_dir: Path = typer.Option(data.ARTIFACTS_DIR, "--output-dir", help="Directory for the rendered panels."),
) -> None:
    """Render every reproducible panel of Figures HL1 and HL2 as a vector PDF plus a PNG proof."""
    # Interactive backends snap the canvas to the display's pixel grid: macOS shaves
    # up to 0.5 % off each panel, which would place mis-scaled in Illustrator.
    plt.switch_backend("Agg")
    source = data.SourceData(source_data)
    for name, draw in panel_renderers(source).items():
        figure = render_panel(name, draw)
        for suffix in ("pdf", "png"):
            save_figure(figure, f"{name}.{suffix}", str(output_dir))
        plt.close(figure)
        width_mm, height_mm = PANEL_SIZES_MM[name]
        logger.info(f"wrote {output_dir / name}.pdf ({width_mm:g} x {height_mm:g} mm)")


if __name__ == "__main__":
    app()
