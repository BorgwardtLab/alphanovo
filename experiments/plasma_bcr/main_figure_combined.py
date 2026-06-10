"""Render the whole of Fig 3 (plasma personalized proteome) as ONE combined figure.

Mirrors the Fig 2 (HLA) treatment: a single ~\\textwidth PDF whose panels share one
font scale and a tight, balanced layout, instead of six separately-scaled ``\\panel``
PDFs stacked in LaTeX. Panels are drawn 1:1 (the manuscript includes the PDF unscaled),
so every panel's fonts sit at the same physical point size on the page.

Rows (reading order a-f, row-major):

  a            WGS personalized-proteome variant recovery (heatmap + per-donor bar)
  b            AlphaNovo peptide-disposition funnel
  c | d        V(D)J track gallery | CDR region composition
  e | f        donor-specific BCR-hit circle | retained peptides by donor

The per-panel draw functions live in ``panels.py`` (shared with ``14_main_figure.py``);
this module only arranges them. Output: ``panel_fig3.{pdf,svg,png}``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
import pandas as pd
import panels
import typer
from loguru import logger
from matplotlib.patches import Rectangle
from plasma_bcr_data import FIGURES_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

TEXTWIDTH_PT = 372.0  # \textwidth of the sn-jnl template, in points
PT_PER_IN = 72.27
LETTER_FS = 8.0
# sn-jnl figure captions are 8 pt (\figurecaptionfont). The figure is included at its
# natural size, so any panel text above this would print larger than the caption -- cap it.
CAPTION_PT = 8.0


def _cap_fonts(fig: mpl.figure.Figure, max_pt: float = CAPTION_PT) -> None:
    """Clamp every text element to <= max_pt so nothing prints larger than the caption."""
    for text in fig.findobj(mtext.Text):
        if text.get_fontsize() > max_pt:
            text.set_fontsize(max_pt)


def _letter(sf: mpl.figure.SubFigure, s: str, x: float = 0.004, y: float = 0.998) -> None:
    """Place a bold panel letter at the top-left of a subfigure (Fig-2 convention)."""
    sf.text(x, y, s, fontsize=LETTER_FS, fontweight="bold", va="top", ha="left", color=panels.TEXT)


def _retitle(ax: mpl.axes.Axes, text: str, x: float = 0.0, fs: float = 7.1) -> None:
    """Re-set a panel's left title at one shared size, nudged right of the bold letter.

    The per-panel draw functions set their own ``loc="left"`` titles; on the axis-off
    panels those collide with the subfigure letter, so we restate them here with a small
    axes-fraction x offset and one consistent size (a Fig-2-style uniform panel header).
    """
    ax.set_title(text, loc="left", fontsize=fs, x=x, color=panels.TEXT)


def draw_wgs_recovery(sf: mpl.figure.SubFigure, results_dir: Path) -> None:
    """Panel a: WGS germline-variant recovery heatmap + per-donor private/shared bar.

    Restyled, trimmed copy of ``wgs_variant_figure.py`` that draws into a supplied
    subfigure (two axes) so it can share the combined figure's font scale. The worked
    cohort-private recoveries (gene/change/score) live in the manuscript caption, not a
    suptitle, to keep the panel compact.
    """
    d = results_dir / "21_wgs_variants"
    mat = pd.read_csv(d / "recovery_matrix.tsv", sep="\t", index_col=0)
    rec = pd.read_csv(d / "recovered_variants.tsv", sep="\t")
    mapping = pd.read_csv(d / "donor_mapping.tsv", sep="\t").set_index("plasma")
    # Strict identity pairing (canonical; mirrors wgs_variant_figure.py): plasma donor Ind_i and
    # WGS sample s_i are the same individual, so the 17 matched donors form the diagonal. A plasma
    # donor with no same-number WGS -- Ind4, since s04 is absent -- is left UNMATCHED and appended
    # as the last row; the leftover WGS sample (s19, no plasma) as the last column. Not force-paired.
    matched = [(p, mapping.loc[p, "wgs"]) for p in mat.index if p in mapping.index]
    plasma = [p for p, _ in matched] + [p for p in mat.index if p not in mapping.index]
    matched_cols = [s for _, s in matched]
    order = matched_cols + [c for c in mat.columns if c not in matched_cols]
    heat = mat.loc[plasma, order]
    row_labels = [str(int(p[3:])) for p in plasma]  # bare donor numbers; the unmatched Ind4 sits last
    col_labels = [str(int(s[1:])) for s in order]  # bare WGS numbers; the unmatched s19 sits last

    # dedicated colorbar column (between heatmap and bar) so the colorbar does not steal
    # height from the heatmap -- keeps the heatmap and the per-donor bar the same height.
    gs = sf.add_gridspec(1, 4, width_ratios=[3.0, 0.13, 0.42, 1.12], wspace=0.0)
    axh = sf.add_subplot(gs[0, 0])
    cax = sf.add_subplot(gs[0, 1])
    axb = sf.add_subplot(gs[0, 3])

    data = heat.to_numpy()
    n_rows, n_cols = data.shape
    x_edges = np.arange(n_cols + 1) - 0.5
    y_edges = np.arange(n_rows + 1) - 0.5
    im = axh.pcolormesh(x_edges, y_edges, data, cmap="Blues", edgecolors="face")
    axh.set_aspect("auto")
    axh.invert_yaxis()  # plasma donor 1 at top (match origin='upper')
    axh.set_xticks(range(len(order)))
    axh.set_xticklabels(col_labels, fontsize=5.6)
    axh.set_yticks(range(len(plasma)))
    axh.set_yticklabels(row_labels, fontsize=5.6)
    axh.tick_params(length=1.4, width=0.45, pad=1.2)
    axh.set_xlabel("WGS donor", fontsize=6.6)
    axh.set_ylabel("plasma donor (de novo)", fontsize=6.6)
    axh.set_title("AlphaNovo reads germline variants off plasma", loc="left", fontsize=7.2)
    for i in range(len(matched)):  # outline only the identity-matched (Ind_i = s_i) diagonal cells
        axh.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#d62728", lw=1.0))
    cb = sf.colorbar(im, cax=cax)
    cb.set_label("recovered variants", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.2, length=1.4, width=0.45)
    cb.outline.set_linewidth(0.4)
    cb.solids.set_edgecolor("face")

    by = (
        rec.assign(kind=rec["private"].map({True: "private", False: "shared"}))
        .groupby(["plasma", "kind"])["change"]
        .nunique()
        .unstack(fill_value=0)
    )
    by = by.reindex(plasma, fill_value=0)
    bottoms = by.get("shared", pd.Series(0, index=by.index))
    axb.barh(range(len(by)), bottoms, color="#9ecae1", label="shared", height=0.82)
    axb.barh(range(len(by)), by.get("private", 0), left=bottoms, color="#d62728", label="cohort-private", height=0.82)
    axb.set_yticks(range(len(by)))
    axb.set_yticklabels(row_labels, fontsize=5.6)
    axb.set_ylim(len(by) - 0.5, -0.5)  # donor 1 at top, tight to the bars (no inverted-margin gap)
    axb.tick_params(length=1.4, width=0.45, pad=1.2)
    axb.set_xlabel("recovered variants", fontsize=6.6)
    axb.set_ylabel("donor", fontsize=6.6, labelpad=1.0)
    # legend above the bars (the top rows are short, but a framed in-panel legend still clipped
    # the donor-5/9/14 bars) -- a horizontal 2-up legend in the header keeps it off every bar.
    axb.legend(
        fontsize=5.6,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    axb.spines[["top", "right"]].set_visible(False)


def _stamp_funnel(
    fig: mpl.figure.Figure,
    ax_slot: mpl.axes.Axes,
    figures_dir: Path,
    results_dir: Path,
    funnel_font: float,
    pad_in: float = 0.02,
) -> Path:
    """Save the matplotlib figure and stamp the Plotly funnel (vector PDF) into ``ax_slot``.

    Maps the reserved slot's window extent into the saved PDF's coordinate frame -- the
    figure is cropped to its (padded) tight bbox, so a slot at figure-inch (x, y) lands at
    PDF point ((x-tb.x0)*72, (y-tb.y0)*72). PyMuPDF then places the same-sized funnel PDF
    there, giving one fully-vector ``panel_fig3.pdf``.
    """
    import fitz
    from sankey_funnel import render_funnel_pdf

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(renderer).padded(pad_in)  # inches, figure frame (y up)
    dpi = fig.get_dpi()
    ext = ax_slot.get_window_extent(renderer)  # display px
    rx0 = (ext.x0 / dpi - tb.x0) * 72.0
    ry0 = (ext.y0 / dpi - tb.y0) * 72.0
    rw = ext.width / dpi * 72.0
    rh = ext.height / dpi * 72.0
    page_h = tb.height * 72.0

    figures_dir.mkdir(parents=True, exist_ok=True)
    base_pdf = figures_dir / "_fig3_base.pdf"
    funnel_pdf = figures_dir / "_fig3_funnel.pdf"
    fig.savefig(base_pdf, bbox_inches=tb, pad_inches=0.0)
    # the sqrt-scaling transparency note lives in the figure caption (legible at 8 pt);
    # in-panel it would be ~3.5 pt, so omit it here.
    render_funnel_pdf(funnel_pdf, width_pt=rw, height_pt=rh, results_dir=results_dir, font_pt=funnel_font, note=False)

    doc = fitz.open(base_pdf)
    page = doc[0]
    rect = fitz.Rect(rx0, page_h - (ry0 + rh), rx0 + rw, page_h - ry0)  # fitz: top-left origin
    with fitz.open(funnel_pdf) as src:
        page.show_pdf_page(rect, src, 0)
    out_pdf = figures_dir / "panel_fig3.pdf"
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()
    # preview PNG rasterised from the final composite (so it includes the funnel)
    with fitz.open(out_pdf) as composite:
        composite[0].get_pixmap(matrix=fitz.Matrix(3, 3)).save(figures_dir / "panel_fig3.png")
    base_pdf.unlink(missing_ok=True)
    funnel_pdf.unlink(missing_ok=True)
    logger.info(f"saved {out_pdf} (Plotly funnel stamped into slot {rw:.0f}x{rh:.0f} pt)")
    return out_pdf


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input)"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
    formats: str = typer.Option("pdf,svg,png", "--formats", help="Comma-separated output formats"),
    width_frac: float = typer.Option(
        0.88,
        "--width-frac",
        help="Canvas width / \\textwidth (sets panel-vs-font density before the width=\\textwidth include)",
    ),
    aspect: float = typer.Option(
        1.262, "--aspect", help="Figure height / width (sized to fit one sn-jnl page with its caption)"
    ),
    funnel: str = typer.Option(
        "plotly", "--funnel", help="Panel b renderer: 'plotly' (Sankey, composited) or 'matplotlib'"
    ),
    funnel_font: float = typer.Option(
        5.4, "--funnel-font", help="Plotly funnel label size (pt); <=8 after the width=\\textwidth scale"
    ),
    scale_text: bool = typer.Option(False, "--scale-text/--no-scale-text", help="Apply panels.scale_figure_text"),
) -> None:
    """Compose all six plasma panels into one ``panel_fig3`` figure."""
    use_plotly = funnel.strip().lower() == "plotly"
    panels.apply_style()
    fig_w = width_frac * TEXTWIDTH_PT / PT_PER_IN
    fig = plt.figure(figsize=(fig_w, fig_w * aspect), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.008, h_pad=0.008, wspace=0.0, hspace=0.0)
    # the Plotly Sankey needs more vertical room than the hand-rolled funnel, so row b is
    # the tallest when it is in use. The c|d row gets a little more height for the track gallery
    # and the thicker region bars; the e|f row is trimmed to absorb it (it carries whitespace).
    ratios = [1.42, 2.35, 1.55, 1.40] if use_plotly else [1.62, 1.66, 1.58, 1.66]
    sf_a, sf_b, sf_cd, sf_ef = fig.subfigures(4, 1, height_ratios=ratios, hspace=0.0)

    # a -- WGS personalized-proteome variant recovery
    draw_wgs_recovery(sf_a, results_dir)
    _letter(sf_a, "a")

    # b -- AlphaNovo peptide-disposition funnel.
    if use_plotly:
        # Reserve an empty slot; a real Plotly Sankey (sqrt link widths so the 719,546->294
        # tail stays visible) is stamped here as vector PDF after savefig (see _stamp_funnel).
        sf_b.text(0.035, 0.992, "AlphaNovo peptide disposition", fontsize=7.1, va="top", ha="left", color=panels.TEXT)
        ax_b = sf_b.add_axes((0.0, 0.0, 1.0, 0.85))
        ax_b.axis("off")
    else:
        # fallback: the hand-rolled matplotlib funnel, its text shrunk to fit the width.
        ax_b = sf_b.add_subplot(1, 1, 1)
        panels.draw_alphanovo_flow(ax_b, panels.load_alphanovo_flow(results_dir))
        for t in ax_b.findobj(mtext.Text):
            t.set_fontsize(t.get_fontsize() * 0.72)
        _retitle(ax_b, "AlphaNovo peptide disposition", x=0.035)
    _letter(sf_b, "b")

    # c | d -- V(D)J track gallery | CDR region composition
    sf_c, sf_d = sf_cd.subfigures(1, 2, width_ratios=[0.60, 0.40], wspace=0.03)
    ax_c = sf_c.add_subplot(1, 1, 1)
    # 2 tracks (not 3): the Plotly funnel takes more of row-b's height, so this row is
    # shorter; two representative tracks keep the region sub-labels off the sequences.
    panels.draw_track_gallery(ax_c, panels.representative_tracks(results_dir), max_tracks=2)
    _retitle(ax_c, "Peptides on antibody V(D)J reads", x=0.04)
    _letter(sf_c, "c")
    ax_d = sf_d.add_subplot(1, 1, 1)
    panels.draw_region(ax_d, panels.load_region_matrix(results_dir))
    _retitle(ax_d, "Retained peptides localize to CDRs")
    _letter(sf_d, "d")

    # e | f -- donor-specific BCR-hit circle | retained peptides by donor
    sf_e, sf_f = sf_ef.subfigures(1, 2, width_ratios=[0.47, 0.53], wspace=0.03)
    ax_e = sf_e.add_subplot(1, 1, 1)
    panels.draw_individual_common_circle(ax_e, panels.load_individual_common_summary(results_dir))
    _retitle(ax_e, "Common hits; donor-specific set", x=0.03)
    _letter(sf_e, "e")
    ax_f = sf_f.add_subplot(1, 1, 1)
    panels.draw_retained_by_donor(ax_f, panels.load_retained_by_donor(results_dir))
    _retitle(ax_f, "Retained antibody-V peptides by donor")
    _letter(sf_f, "f")

    if scale_text:
        panels.scale_figure_text(fig)
    _cap_fonts(fig, CAPTION_PT)  # nothing prints larger than the 8 pt caption

    figures_dir.mkdir(parents=True, exist_ok=True)
    # The subfigure grid fixes the panel placement; constrained_layout only fine-tunes padding
    # and emits a benign "axes collapsed to zero" notice on the tight-bbox pass. Export is fine.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="constrained_layout not applied")
        if use_plotly:
            _stamp_funnel(fig, ax_b, figures_dir, results_dir, funnel_font)  # -> panel_fig3.{pdf,png}
        else:
            for fmt in [f.strip() for f in formats.split(",") if f.strip()]:
                out = figures_dir / f"panel_fig3.{fmt}"
                fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.02)
                logger.info(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    app()
